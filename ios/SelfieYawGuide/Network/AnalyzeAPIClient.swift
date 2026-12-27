import Foundation

public enum AnalyzeAPIError: Error, Equatable {
    case clientRejected(statusCode: Int, message: String)
    case serverOrNetworkFailed(message: String)
    case invalidConfiguration
}

public enum AnalyzeOutcome: Equatable, Sendable {
    case live(AnalyzeResponseDTO)
    case offlineFallback(AnalyzeResponseDTO, reason: String)
}

public final class AnalyzeAPIClient {
    public static let cacheKey = "last_analyze_response_v1"

    private let baseURLString: String
    private let apiKey: String
    private let session: URLSession
    private let defaults: UserDefaults

    public init(
        baseURLString: String = (Bundle.main.object(forInfoDictionaryKey: "ANALYZE_API_BASE_URL") as? String) ?? "",
        apiKey: String = (Bundle.main.object(forInfoDictionaryKey: "ANALYZE_API_KEY") as? String) ?? "",
        session: URLSession = .shared,
        defaults: UserDefaults = .standard
    ) {
        self.baseURLString = baseURLString.trimmingCharacters(in: CharacterSet(charactersIn: "/"))
        self.apiKey = apiKey
        self.session = session
        self.defaults = defaults
    }

    public func loadCachedResponse() -> AnalyzeResponseDTO? {
        guard let data = defaults.data(forKey: Self.cacheKey) else { return nil }
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        return try? decoder.decode(AnalyzeResponseDTO.self, from: data)
    }

    public func saveCachedResponse(_ response: AnalyzeResponseDTO) {
        let encoder = JSONEncoder()
        encoder.keyEncodingStrategy = .convertToSnakeCase
        if let data = try? encoder.encode(response) {
            defaults.set(data, forKey: Self.cacheKey)
        }
    }

    public func analyze(
        metadata: AnalyzeRequestMetadataDTO,
        imagesByFrameId: [String: Data]
    ) async throws -> AnalyzeOutcome {
        guard let url = URL(string: "\(baseURLString)/api/v1/sessions/analyze") else {
            if let cached = loadCachedResponse() {
                return .offlineFallback(cached, reason: "서버 URL 미설정 — 오프라인 캐시 사용")
            }
            throw AnalyzeAPIError.invalidConfiguration
        }

        let boundary = "Boundary-\(UUID().uuidString)"
        var request = URLRequest(url: url)
        request.httpMethod = "POST"
        request.timeoutInterval = 4.0
        request.setValue("multipart/form-data; boundary=\(boundary)", forHTTPHeaderField: "Content-Type")
        if !apiKey.isEmpty {
            request.setValue(apiKey, forHTTPHeaderField: "X-API-Key")
        }

        let encoder = JSONEncoder()
        encoder.keyEncodingStrategy = .convertToSnakeCase
        let metaData = try encoder.encode(metadata)
        request.httpBody = Self.buildMultipartBody(
            boundary: boundary,
            metadataJSON: metaData,
            imagesByFrameId: imagesByFrameId
        )

        do {
            let (data, response) = try await session.data(for: request)
            guard let http = response as? HTTPURLResponse else {
                return try fallbackOrThrow(reason: "비정상 서버 응답")
            }
            if (200..<300).contains(http.statusCode) {
                let decoder = JSONDecoder()
                decoder.keyDecodingStrategy = .convertFromSnakeCase
                let parsed = try decoder.decode(AnalyzeResponseDTO.self, from: data)
                saveCachedResponse(parsed)
                return .live(parsed)
            } else if (400..<500).contains(http.statusCode) {
                let msg = String(data: data, encoding: .utf8) ?? "요청 오류"
                throw AnalyzeAPIError.clientRejected(statusCode: http.statusCode, message: msg)
            } else {
                return try fallbackOrThrow(reason: "서버 오류 (HTTP \(http.statusCode))")
            }
        } catch let apiErr as AnalyzeAPIError {
            throw apiErr
        } catch {
            return try fallbackOrThrow(reason: "네트워크 연결 실패: \(error.localizedDescription)")
        }
    }

    private func fallbackOrThrow(reason: String) throws -> AnalyzeOutcome {
        if let cached = loadCachedResponse() {
            return .offlineFallback(cached, reason: reason)
        }
        throw AnalyzeAPIError.serverOrNetworkFailed(message: reason)
    }

    public static func buildMultipartBody(
        boundary: String,
        metadataJSON: Data,
        imagesByFrameId: [String: Data]
    ) -> Data {
        var body = Data()
        let lineBreak = "\r\n"

        body.append(Data("--\(boundary)\(lineBreak)".utf8))
        body.append(Data("Content-Disposition: form-data; name=\"metadata\"\(lineBreak)".utf8))
        body.append(Data("Content-Type: application/json\(lineBreak)\(lineBreak)".utf8))
        body.append(metadataJSON)
        body.append(Data(lineBreak.utf8))

        for (frameId, jpeg) in imagesByFrameId.sorted(by: { $0.key < $1.key }) {
            body.append(Data("--\(boundary)\(lineBreak)".utf8))
            body.append(Data("Content-Disposition: form-data; name=\"images\"; filename=\"\(frameId).jpg\"\(lineBreak)".utf8))
            body.append(Data("Content-Type: image/jpeg\(lineBreak)\(lineBreak)".utf8))
            body.append(jpeg)
            body.append(Data(lineBreak.utf8))
        }

        body.append(Data("--\(boundary)--\(lineBreak)".utf8))
        return body
    }
}
