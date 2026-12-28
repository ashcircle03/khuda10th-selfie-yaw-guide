import { initializeApp } from "https://www.gstatic.com/firebasejs/11.6.0/firebase-app.js";
import {
  getAuth,
  signInAnonymously,
} from "https://www.gstatic.com/firebasejs/11.6.0/firebase-auth.js";
import {
  getFirestore,
  collection,
  doc,
  getDocs,
  query,
  serverTimestamp,
  setDoc,
  where,
} from "https://www.gstatic.com/firebasejs/11.6.0/firebase-firestore.js";
import { EXPECTED_TEAM_CODE, firebaseConfig } from "./firebase-config.js";

const LOCAL_STORAGE_KEY = "khuda_yaw_vote_backup_v1";

// Empirically verified on web_vote/public/images/london_001_neutral_{L,R}.jpg:
// - img_left_cheek (_L.jpg, canonical yaw < 0) naturally faces viewer's LEFT.
// - img_right_cheek (_R.jpg, canonical yaw > 0) naturally faces viewer's RIGHT.
function shouldMirror(side, facingDir) {
  if (facingDir === "left") return side === "right_cheek";
  return side === "left_cheek";
}

function hashString(str) {
  let h = 2166136261;
  for (let i = 0; i < str.length; i += 1) {
    h ^= str.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return h >>> 0;
}

function mulberry32(seed) {
  let a = seed >>> 0;
  return function rand() {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function seededShuffle(items, seed) {
  const arr = [...items];
  const rand = mulberry32(seed);
  for (let i = arr.length - 1; i > 0; i -= 1) {
    const j = Math.floor(rand() * (i + 1));
    [arr[i], arr[j]] = [arr[j], arr[i]];
  }
  return arr;
}

function loadLocalBackup() {
  try {
    const raw = localStorage.getItem(LOCAL_STORAGE_KEY);
    return raw ? JSON.parse(raw) : { votes: {}, raterName: "" };
  } catch {
    return { votes: {}, raterName: "" };
  }
}

function saveLocalBackup(state) {
  try {
    localStorage.setItem(
      LOCAL_STORAGE_KEY,
      JSON.stringify({
        raterUid: state.uid,
        raterName: state.raterName,
        votes: state.votes,
      })
    );
  } catch {
    // Ignore storage quota errors
  }
}

const el = {
  saveStatus: document.getElementById("saveStatus"),
  startScreen: document.getElementById("startScreen"),
  voteScreen: document.getElementById("voteScreen"),
  doneScreen: document.getElementById("doneScreen"),
  startForm: document.getElementById("startForm"),
  raterName: document.getElementById("raterName"),
  teamCode: document.getElementById("teamCode"),
  startError: document.getElementById("startError"),
  startBtn: document.getElementById("startBtn"),
  pilotLabel: document.getElementById("pilotLabel"),
  allLabel: document.getElementById("allLabel"),
  progressText: document.getElementById("progressText"),
  batchBadge: document.getElementById("batchBadge"),
  progressBar: document.getElementById("progressBar"),
  cardA: document.getElementById("cardA"),
  cardB: document.getElementById("cardB"),
  imgA: document.getElementById("imgA"),
  imgB: document.getElementById("imgB"),
  btnA: document.getElementById("btnA"),
  btnTie: document.getElementById("btnTie"),
  btnB: document.getElementById("btnB"),
  btnUndo: document.getElementById("btnUndo"),
  facingHint: document.getElementById("facingHint"),
  doneTitle: document.getElementById("doneTitle"),
  doneSubtitle: document.getElementById("doneSubtitle"),
  statTotal: document.getElementById("statTotal"),
  statA: document.getElementById("statA"),
  statTie: document.getElementById("statTie"),
  statB: document.getElementById("statB"),
  continueAllBtn: document.getElementById("continueAllBtn"),
  downloadBackupBtn: document.getElementById("downloadBackupBtn"),
  reviewBackBtn: document.getElementById("reviewBackBtn"),
};

const state = {
  db: null,
  auth: null,
  uid: null,
  raterName: "",
  teamCode: "",
  manifest: null,
  batchMode: "pilot",
  queue: [],
  cursor: 0,
  votes: {}, // pairId -> vote record
  presentations: {}, // pairId -> { aSide, facingDir }
  history: [], // stack of pairIds voted in this session for undo
  shownAt: 0,
  busy: false,
  firebaseReady: false,
};

function setSaveBadge(text, mode = "") {
  el.saveStatus.textContent = text;
  el.saveStatus.className = `save-badge ${mode}`.trim();
}

function showScreen(name) {
  el.startScreen.hidden = name !== "start";
  el.voteScreen.hidden = name !== "vote";
  el.doneScreen.hidden = name !== "done";
}

function getPresentation(pairId) {
  if (!state.presentations[pairId]) {
    const existing = state.votes[pairId];
    if (existing && existing.aSide && existing.facingDir) {
      state.presentations[pairId] = {
        aSide: existing.aSide,
        facingDir: existing.facingDir,
      };
    } else {
      const rand = mulberry32(hashString(`${state.uid || "anon"}::${pairId}`));
      state.presentations[pairId] = {
        aSide: rand() < 0.5 ? "left_cheek" : "right_cheek",
        facingDir: rand() < 0.5 ? "left" : "right",
      };
    }
  }
  return state.presentations[pairId];
}

function buildQueue(mode) {
  const all = state.manifest.pairs;
  const seedBase = hashString(state.uid || "local");
  const pilotPairs = seededShuffle(
    all.filter((p) => p.batch === "pilot"),
    seedBase ^ 0x11a5
  );
  if (mode === "pilot") {
    return pilotPairs;
  }
  const mainPairs = seededShuffle(
    all.filter((p) => p.batch === "main"),
    seedBase ^ 0x22b7
  );
  return [...pilotPairs, ...mainPairs];
}

function preloadNext(idx) {
  for (let offset = 1; offset <= 2; offset += 1) {
    const nextPair = state.queue[idx + offset];
    if (!nextPair) continue;
    const im1 = new Image();
    im1.src = nextPair.img_left_cheek;
    const im2 = new Image();
    im2.src = nextPair.img_right_cheek;
  }
}

function renderCurrent() {
  if (state.cursor >= state.queue.length) {
    renderDone();
    return;
  }
  const pair = state.queue[state.cursor];
  const pres = getPresentation(pair.pair_id);
  const bSide = pres.aSide === "left_cheek" ? "right_cheek" : "left_cheek";
  const srcA = pres.aSide === "left_cheek" ? pair.img_left_cheek : pair.img_right_cheek;
  const srcB = bSide === "left_cheek" ? pair.img_left_cheek : pair.img_right_cheek;

  el.imgA.src = srcA;
  el.imgB.src = srcB;
  el.imgA.classList.toggle("mirrored", shouldMirror(pres.aSide, pres.facingDir));
  el.imgB.classList.toggle("mirrored", shouldMirror(bSide, pres.facingDir));

  const prev = state.votes[pair.pair_id];
  el.cardA.classList.toggle("selected", prev?.choiceRaw === "A");
  el.cardB.classList.toggle("selected", prev?.choiceRaw === "B");

  const doneCount = state.queue.filter((p) => Boolean(state.votes[p.pair_id])).length;
  el.progressText.textContent = `${state.cursor + 1} / ${state.queue.length} (저장 ${doneCount}건)`;
  el.batchBadge.textContent = pair.batch === "pilot" ? "PILOT" : "MAIN";
  const pct = state.queue.length > 0 ? Math.round((doneCount / state.queue.length) * 100) : 0;
  el.progressBar.style.width = `${pct}%`;

  el.btnUndo.disabled = state.cursor === 0;
  el.facingHint.textContent =
    pres.facingDir === "left" ? "두 사진 모두 왼쪽 시선으로 정렬됨" : "두 사진 모두 오른쪽 시선으로 정렬됨";

  state.shownAt = performance.now();
  showScreen("vote");
  preloadNext(state.cursor);
}

function renderDone() {
  const rows = state.queue
    .map((p) => state.votes[p.pair_id])
    .filter(Boolean);
  const cntA = rows.filter((r) => r.choiceRaw === "A").length;
  const cntB = rows.filter((r) => r.choiceRaw === "B").length;
  const cntTie = rows.filter((r) => r.choiceRaw === "tie").length;

  el.statTotal.textContent = String(rows.length);
  el.statA.textContent = String(cntA);
  el.statTie.textContent = String(cntTie);
  el.statB.textContent = String(cntB);

  const remainingMain = state.manifest.pairs.filter(
    (p) => p.batch === "main" && !state.votes[p.pair_id]
  ).length;
  const hasMoreMain = remainingMain > 0;
  el.continueAllBtn.hidden = !hasMoreMain;
  if (hasMoreMain) {
    el.continueAllBtn.textContent = `나머지 ${remainingMain}쌍 이어서 투표하기`;
  }

  if (state.batchMode === "pilot") {
    el.doneTitle.textContent = "파일럿 50쌍 완료!";
    el.doneSubtitle.textContent = state.firebaseReady
      ? "모든 응답이 Firebase Firestore에 자동 저장되었습니다. 시간이 되면 나머지 전체 쌍도 이어서 진행할 수 있습니다."
      : "로컬 백업에 저장되었습니다. 아래 JSON 백업 파일을 팀장에게 공유해 주세요.";
  } else {
    el.doneTitle.textContent = "전체 쌍 투표 완료!";
    el.doneSubtitle.textContent = state.firebaseReady
      ? "모든 응답이 Firebase Firestore에 자동 저장되었습니다. 수고하셨습니다!"
      : "로컬 백업에 저장되었습니다. 아래 JSON 백업 파일을 팀장에게 공유해 주세요.";
  }

  showScreen("done");
}

async function submitVote(choiceRaw) {
  if (state.busy || state.cursor >= state.queue.length) return;
  const pair = state.queue[state.cursor];
  const pres = getPresentation(pair.pair_id);
  const bSide = pres.aSide === "left_cheek" ? "right_cheek" : "left_cheek";
  const choiceCanonical =
    choiceRaw === "tie" ? "tie" : choiceRaw === "A" ? pres.aSide : bSide;
  const elapsedMs = Math.min(3600000, Math.max(0, Math.round(performance.now() - state.shownAt)));

  const localRecord = {
    pairId: pair.pair_id,
    batch: pair.batch,
    raterUid: state.uid,
    raterName: state.raterName,
    choiceRaw,
    choiceCanonical,
    aSide: pres.aSide,
    facingDir: pres.facingDir,
    elapsedMs,
    teamCode: state.teamCode,
    updatedAtIso: new Date().toISOString(),
  };

  const existed = Boolean(state.votes[pair.pair_id]);
  state.busy = true;
  el.btnA.disabled = true;
  el.btnTie.disabled = true;
  el.btnB.disabled = true;
  setSaveBadge("저장 중…", "saving");

  try {
    if (state.firebaseReady && state.db && state.uid) {
      const voteId = `${state.uid}_${pair.pair_id}`;
      const ref = doc(state.db, "votes", voteId);
      const payload = {
        pairId: pair.pair_id,
        batch: pair.batch,
        raterUid: state.uid,
        raterName: state.raterName,
        choiceRaw,
        choiceCanonical,
        aSide: pres.aSide,
        facingDir: pres.facingDir,
        elapsedMs,
        teamCode: state.teamCode,
        updatedAt: serverTimestamp(),
      };
      if (!existed) {
        payload.createdAt = serverTimestamp();
      }
      await setDoc(ref, payload, { merge: true });
      setSaveBadge("실시간 저장됨", "ok");
    } else {
      setSaveBadge("로컬 백업 저장", "ok");
    }

    state.votes[pair.pair_id] = localRecord;
    saveLocalBackup(state);
    state.history.push(pair.pair_id);
    state.cursor += 1;
    renderCurrent();
  } catch (err) {
    console.error("Vote save failed:", err);
    setSaveBadge("저장 실패 (코드/네트워크 확인)", "err");
    alert(`저장에 실패했습니다: ${err?.message || err}\n팀 접속 코드와 네트워크 연결을 확인해 주세요.`);
  } finally {
    state.busy = false;
    el.btnA.disabled = false;
    el.btnTie.disabled = false;
    el.btnB.disabled = false;
  }
}

function undoVote() {
  if (state.busy || state.cursor <= 0) return;
  state.cursor -= 1;
  renderCurrent();
}

function downloadBackupJson() {
  const payload = {
    dataset: state.manifest?.dataset || "london_v1",
    raterUid: state.uid,
    raterName: state.raterName,
    exportedAt: new Date().toISOString(),
    votes: Object.values(state.votes),
  };
  const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = `london_votes_${state.raterName || "rater"}_${Date.now()}.json`;
  a.click();
  URL.revokeObjectURL(url);
}

async function init() {
  try {
    const resp = await fetch("./pairs.json", { cache: "no-store" });
    if (!resp.ok) throw new Error(`pairs.json HTTP ${resp.status}`);
    state.manifest = await resp.json();
    el.pilotLabel.textContent = `파일럿 ${state.manifest.pilot_count}쌍 (추천 · 약 5분)`;
    el.allLabel.textContent = `전체 ${state.manifest.total_count}쌍 (무표정 + 미소)`;
  } catch (err) {
    el.startError.hidden = false;
    el.startError.textContent = `데이터 로드 실패: ${err.message}`;
    el.startBtn.disabled = true;
    return;
  }

  const backup = loadLocalBackup();
  if (backup.raterName) {
    el.raterName.value = backup.raterName;
  }

  if (firebaseConfig && firebaseConfig.projectId) {
    try {
      const app = initializeApp(firebaseConfig);
      state.auth = getAuth(app);
      state.db = getFirestore(app);
      state.firebaseReady = true;
      setSaveBadge("Firebase 연결됨", "ok");
    } catch (err) {
      console.error("Firebase init failed:", err);
      setSaveBadge("Firebase 오류", "err");
    }
  } else {
    setSaveBadge("로컬 백업 모드", "saving");
  }
}

el.startForm.addEventListener("submit", async (evt) => {
  evt.preventDefault();
  el.startError.hidden = true;

  const name = el.raterName.value.trim();
  const code = el.teamCode.value.trim();
  const mode = document.querySelector('input[name="batchMode"]:checked')?.value || "pilot";

  if (!name) {
    el.startError.hidden = false;
    el.startError.textContent = "닉네임을 입력해 주세요.";
    return;
  }
  if (code !== EXPECTED_TEAM_CODE) {
    el.startError.hidden = false;
    el.startError.textContent = "팀 접속 코드가 올바르지 않습니다.";
    return;
  }

  el.startBtn.disabled = true;
  el.startBtn.textContent = "준비 중…";
  state.raterName = name;
  state.teamCode = code;
  state.batchMode = mode;

  try {
    if (state.firebaseReady && state.auth && state.db) {
      const cred = await signInAnonymously(state.auth);
      state.uid = cred.user.uid;
      // Restore previously saved votes for resume support
      const q = query(collection(state.db, "votes"), where("raterUid", "==", state.uid));
      const snap = await getDocs(q);
      snap.forEach((d) => {
        const data = d.data();
        state.votes[data.pairId] = data;
      });
      setSaveBadge(`연결됨 (${Object.keys(state.votes).length}건 복원)`, "ok");
    } else {
      const backup = loadLocalBackup();
      state.uid = backup.raterUid || `local_${hashString(name).toString(16)}`;
      state.votes = backup.votes || {};
    }

    state.queue = buildQueue(mode);
    const firstUnvoted = state.queue.findIndex((p) => !state.votes[p.pair_id]);
    state.cursor = firstUnvoted === -1 ? state.queue.length : firstUnvoted;
    saveLocalBackup(state);
    renderCurrent();
  } catch (err) {
    console.error("Start failed:", err);
    el.startError.hidden = false;
    el.startError.textContent = `시작 실패: ${err?.message || err}`;
  } finally {
    el.startBtn.disabled = false;
    el.startBtn.textContent = "투표 시작하기";
  }
});

el.cardA.addEventListener("click", () => submitVote("A"));
el.cardB.addEventListener("click", () => submitVote("B"));
el.btnA.addEventListener("click", () => submitVote("A"));
el.btnTie.addEventListener("click", () => submitVote("tie"));
el.btnB.addEventListener("click", () => submitVote("B"));
el.btnUndo.addEventListener("click", undoVote);
el.downloadBackupBtn.addEventListener("click", downloadBackupJson);
el.reviewBackBtn.addEventListener("click", () => {
  if (state.queue.length > 0) {
    state.cursor = state.queue.length - 1;
    renderCurrent();
  }
});
el.continueAllBtn.addEventListener("click", () => {
  state.batchMode = "all";
  state.queue = buildQueue("all");
  const firstUnvoted = state.queue.findIndex((p) => !state.votes[p.pair_id]);
  state.cursor = firstUnvoted === -1 ? state.queue.length : firstUnvoted;
  renderCurrent();
});

window.addEventListener("keydown", (evt) => {
  if (el.voteScreen.hidden) return;
  const tag = evt.target?.tagName?.toLowerCase();
  if (tag === "input" || tag === "textarea") return;

  const key = evt.key.toLowerCase();
  if (key === "arrowleft" || key === "a") {
    evt.preventDefault();
    submitVote("A");
  } else if (key === "arrowright" || key === "b") {
    evt.preventDefault();
    submitVote("B");
  } else if (key === "arrowdown" || key === "s") {
    evt.preventDefault();
    submitVote("tie");
  } else if (key === "z" || key === "backspace") {
    evt.preventDefault();
    undoVote();
  }
});

init();
