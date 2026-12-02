import Foundation
import CoreGraphics
import ImageIO
import UniformTypeIdentifiers

struct ImageRecord: Decodable, Identifiable, Equatable {
    struct Dimensions: Decodable, Equatable { let width, height: Int }
    struct Center: Decodable, Equatable { let x, y: Int; let positive: Bool }
    let clicks: [Center]?
    let id: String
    let name: String?
    let revision, clickCount: Int
    let originalSize, workingSize: Dimensions
    let status: String
    let hasMask: Bool
    let predictionSource: String?
    let acceptedThreshold: Double?

    var title: String { name?.isEmpty == false ? name! : "Image \(id.prefix(8))" }
    var completed: Bool { status == "complete" }
    var statusLabel: String { completed ? "Complete" : (hasMask ? "In review" : "Unprocessed") }
}

struct ServiceError: LocalizedError {
    var message: String
    var code: Int = 0
    var errorDescription: String? { message }
}

enum ReviewEdit {
    case automatic, undo, feedback(Int, Int, Bool), complete(Double)
}

protocol InferenceProvider {
    func library() async throws -> [ImageRecord]
    func record(_ id: String) async throws -> ImageRecord
    func upload(_ data: Data, name: String, mime: String) async throws -> ImageRecord
    func original(_ id: String) async throws -> Data
    func layer(_ image: ImageRecord, threshold: Double, soft: Bool) async throws -> Data
    func edit(_ image: ImageRecord, _ action: ReviewEdit) async throws -> ImageRecord
    func approvedMask(_ id: String) async throws -> Data
    func delete(_ image: ImageRecord) async throws
}

struct MacProvider: InferenceProvider {
    let url: URL
    let token: String
    private static let session: URLSession = {
        let config = URLSessionConfiguration.ephemeral
        config.timeoutIntervalForRequest = 120
        config.urlCache = nil
        config.connectionProxyDictionary = ["HTTPEnable": 0, "HTTPSEnable": 0, "SOCKSEnable": 0,
                                            "ProxyAutoConfigEnable": 0, "ProxyAutoDiscoveryEnable": 0,
                                            "ExceptionsList": ["127.0.0.1"]]
        return URLSession(configuration: config)
    }()
    private let collection = "v1/sessions"

    init(address: String, token: String) throws {
        let trimmed = address.trimmingCharacters(in: .whitespacesAndNewlines)
        guard let components = URLComponents(string: trimmed), let url = components.url,
              components.scheme == "http", components.host == "127.0.0.1", components.port != nil,
              components.user == nil, components.password == nil,
              components.query == nil, components.fragment == nil else {
            throw ServiceError(message: "The desktop app uses its own local inference engine.")
        }
        self.url = url
        self.token = token
    }

    private func request(_ path: String, method: String = "GET", query: [String: String] = [:],
                         body: Data? = nil, mime: String? = nil) async throws -> Data {
        var components = URLComponents(url: url.appendingPathComponent(path), resolvingAgainstBaseURL: false)!
        if !query.isEmpty { components.queryItems = query.map { URLQueryItem(name: $0.key, value: $0.value) } }
        var req = URLRequest(url: components.url!)
        req.httpMethod = method
        req.httpBody = body
        if let mime { req.setValue(mime, forHTTPHeaderField: "Content-Type") }
        if !token.isEmpty { req.setValue("Bearer " + token, forHTTPHeaderField: "Authorization") }
        let (data, response) = try await Self.session.data(for: req)
        guard let http = response as? HTTPURLResponse else { throw ServiceError(message: "Invalid Mac response.") }
        guard (200..<300).contains(http.statusCode) else {
            let detail = (try? JSONSerialization.jsonObject(with: data) as? [String: Any])?["detail"]
            let message = detail as? String ?? (detail as? [String: Any])?["message"] as? String
            throw ServiceError(message: message ?? "Mac returned HTTP \(http.statusCode).", code: http.statusCode)
        }
        return data
    }

    private func decode<T: Decodable>(_ type: T.Type, _ data: Data) throws -> T {
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        return try decoder.decode(type, from: data)
    }

    func checkServer() async throws -> Bool {
        struct Health: Decodable { let pipeline: String?; let features: [String]? }
        let health = try decode(Health.self, await request("health"))
        guard health.pipeline == "whole-frame-v1" else {
            throw ServiceError(message: "The local engine does not support whole-frame inference.")
        }
        return health.features?.contains("delete_image") == true
    }

    func library() async throws -> [ImageRecord] {
        var rows: [ImageRecord] = []
        var seen: Set<String> = []
        var offset = 0
        while true {
            let page = try decode([ImageRecord].self, await request(collection, query: ["limit": "200", "offset": "\(offset)"]))
            rows += page.filter { seen.insert($0.id).inserted }
            if page.count < 200 { return rows }
            offset += page.count
        }
    }

    func record(_ id: String) async throws -> ImageRecord {
        try decode(ImageRecord.self, await request("\(collection)/\(id)"))
    }

    func upload(_ data: Data, name: String, mime: String) async throws -> ImageRecord {
        try decode(ImageRecord.self, await request(collection, method: "POST", query: ["name": name], body: data, mime: mime))
    }

    func original(_ id: String) async throws -> Data { try await request("\(collection)/\(id)/original") }

    func layer(_ image: ImageRecord, threshold: Double, soft: Bool) async throws -> Data {
        var query = ["revision": String(image.revision)]
        if !soft { query["threshold"] = String(threshold) }
        return try await request("\(collection)/\(image.id)/" + (soft ? "prediction" : "mask"), query: query)
    }

    func edit(_ image: ImageRecord, _ action: ReviewEdit) async throws -> ImageRecord {
        var fields: [String: Any] = ["revision": image.revision]
        let path: String
        switch action {
        case .automatic: path = "automatic"
        case .undo: path = "undo"
        case let .complete(t): path = "complete"; fields["threshold"] = t
        case let .feedback(x, y, positive):
            path = "feedback"
            let size = image.workingSize
            let marked = try Self.centerPNG(width: size.width, height: size.height, point: (x, y))
            let empty = try Self.centerPNG(width: size.width, height: size.height, point: nil)
            fields["positive"] = (positive ? marked : empty).base64EncodedString()
            fields["negative"] = (positive ? empty : marked).base64EncodedString()
        }
        let body = try JSONSerialization.data(withJSONObject: fields)
        return try decode(ImageRecord.self, await request("\(collection)/\(image.id)/\(path)", method: "POST",
                                                          body: body, mime: "application/json"))
    }

    private static func centerPNG(width: Int, height: Int, point: (Int, Int)?) throws -> Data {
        guard width == 1024, height == 1024 else { throw ServiceError(message: "Unsupported feedback grid.") }
        var pixels = Data(count: width * height)
        if let (x, y) = point {
            guard (0..<width).contains(x), (0..<height).contains(y) else { throw ServiceError(message: "Tap outside image.") }
            pixels[y * width + x] = 255
        }
        let output = NSMutableData()
        guard let provider = CGDataProvider(data: pixels as CFData),
              let image = CGImage(width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 8,
                                  bytesPerRow: width, space: CGColorSpaceCreateDeviceGray(),
                                  bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.none.rawValue),
                                  provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent),
              let writer = CGImageDestinationCreateWithData(output, UTType.png.identifier as CFString, 1, nil)
        else { throw ServiceError(message: "Could not create the feedback map.") }
        CGImageDestinationAddImage(writer, image, nil)
        guard CGImageDestinationFinalize(writer) else { throw ServiceError(message: "Could not encode feedback.") }
        return output as Data
    }

    func approvedMask(_ id: String) async throws -> Data { try await request("\(collection)/\(id)/ground-truth") }

    func delete(_ image: ImageRecord) async throws {
        _ = try await request("\(collection)/\(image.id)/image", method: "DELETE", query: ["revision": String(image.revision)])
    }
}
