import AppKit
import XCTest
@testable import FundusReview

@MainActor
final class MacReviewTests: XCTestCase {
    private func fixture(at url: URL) throws -> Data {
        let width = 480, height = 320
        let bitmap = try XCTUnwrap(NSBitmapImageRep(bitmapDataPlanes: nil, pixelsWide: width, pixelsHigh: height,
            bitsPerSample: 8, samplesPerPixel: 3, hasAlpha: false, isPlanar: false, colorSpaceName: .deviceRGB,
            bytesPerRow: width * 3, bitsPerPixel: 24))
        let pixels = try XCTUnwrap(bitmap.bitmapData)
        for y in 0..<height {
            for x in 0..<width {
                let index = 3 * (y * width + x)
                pixels[index] = UInt8((x + y) % 210)
                pixels[index + 1] = UInt8(y % 180)
                pixels[index + 2] = UInt8(x % 120)
            }
        }
        let data = try XCTUnwrap(bitmap.representation(using: .png, properties: [:]))
        try data.write(to: url)
        return data
    }

    func testMissingEnvironmentOffersSetupAndRemoteAddressIsRejected() async {
        let missing = URL(fileURLWithPath: "/missing-" + UUID().uuidString)
        let config = EngineConfiguration(repository: missing, vgg: missing, ritm: missing, database: missing)
        let engine = DesktopEngine()
        do {
            _ = try await engine.start(config)
            XCTFail("Unexpected engine startup")
        } catch {
            XCTAssertTrue(error.localizedDescription.contains("Engine setup"))
            if case .failed = engine.phase {} else { XCTFail("Expected a recoverable setup error") }
        }
        XCTAssertThrowsError(try MacProvider(address: "https://example.com", token: ""))
    }

    func testNativeWorkflowAndReopen() async throws {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: false)
        defer { try? FileManager.default.removeItem(at: directory) }
        let source = directory.appendingPathComponent("generated.png")
        let originalBytes = try fixture(at: source)
        let installed = EngineConfiguration.installed
        let config = EngineConfiguration(repository: installed.repository, vgg: installed.vgg, ritm: installed.ritm,
                                         database: directory.appendingPathComponent("test.sqlite3"))
        let engine = DesktopEngine()
        defer { engine.stop() }
        var api = try await engine.start(config)
        XCTAssertEqual(api.url.host, "127.0.0.1")
        let (_, unauthenticated) = try await URLSession.shared.data(from: api.url.appendingPathComponent("health"))
        XCTAssertEqual((unauthenticated as? HTTPURLResponse)?.statusCode, 401)
        let model = ReviewModel()
        try await model.openLibrary(using: api)
        XCTAssertTrue(model.images.isEmpty)
        await model.importFile(source)
        let imported = try XCTUnwrap(model.current, model.error ?? "Import failed")
        XCTAssertEqual(imported.originalSize.width, 480)
        XCTAssertNotNil(model.original)
        await model.edit(.automatic, label: "Auto")
        let initial = try XCTUnwrap(model.current)
        XCTAssertEqual(initial.predictionSource, "vgg")
        XCTAssertNotNil(model.overlay)

        // Independent rectangular fixture, letterbox and top-left native coordinates.
        let window = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 720, height: 640),
                              styleMask: [.borderless], backing: .buffered, defer: false)
        let canvas = FundusCanvas(frame: CGRect(x: 0, y: 0, width: 720, height: 640))
        window.contentView = canvas
        canvas.setImage(try XCTUnwrap(model.original), record: initial)
        XCTAssertEqual(canvas.imageRect, CGRect(x: 0, y: 80, width: 720, height: 480))
        XCTAssertNil(canvas.gridPoint(at: CGPoint(x: 10, y: 20)))
        let landmark = CGPoint(x: 180, y: 200)
        var taps: [(Int, Int)] = []
        canvas.click = { taps.append(($0, $1)) }
        func event(_ type: NSEvent.EventType, _ point: CGPoint) throws -> NSEvent {
            try XCTUnwrap(NSEvent.mouseEvent(with: type, location: canvas.convert(point, to: nil),
                modifierFlags: [], timestamp: 1, windowNumber: window.windowNumber,
                context: nil, eventNumber: 1, clickCount: 1, pressure: 1))
        }
        canvas.mouseDown(with: try event(.leftMouseDown, landmark))
        canvas.mouseUp(with: try event(.leftMouseUp, landmark))
        XCTAssertEqual(taps.first?.0, 256)
        XCTAssertEqual(taps.first?.1, 256)
        let first = try XCTUnwrap(taps.first)
        await model.edit(.feedback(first.0, first.1, true), label: "Add")
        let positive = try XCTUnwrap(model.current)
        let positivePNG = try await api.layer(positive, threshold: 0.5, soft: true)
        canvas.scale(by: 2, around: landmark)
        let shifted = CGPoint(x: landmark.x + 42, y: landmark.y + 18)
        canvas.mouseDown(with: try event(.leftMouseDown, landmark))
        canvas.mouseDragged(with: try event(.leftMouseDragged, shifted))
        canvas.mouseUp(with: try event(.leftMouseUp, shifted))
        XCTAssertEqual(taps.count, 1)
        let nextPoint = CGPoint(x: shifted.x + 144, y: shifted.y + 96)
        canvas.mouseDown(with: try event(.leftMouseDown, nextPoint))
        canvas.mouseUp(with: try event(.leftMouseUp, nextPoint))
        let second = try XCTUnwrap(taps.last)
        XCTAssertEqual(second.0, 358)
        XCTAssertEqual(second.1, 358)
        await model.edit(.feedback(second.0, second.1, false), label: "Remove")
        XCTAssertEqual(model.current?.clicks?.last?.positive, false)
        XCTAssertEqual(model.current?.clickCount, 2)
        await model.edit(.undo, label: "Undo")
        let restored = try await api.layer(try XCTUnwrap(model.current), threshold: 0.5, soft: true)
        XCTAssertEqual(restored, positivePNG)

        // Stop and reopen without a user-started service. Resume from disk.
        engine.stop()
        api = try await engine.start(config)
        try await model.openLibrary(using: api)
        await model.select(imported.id)
        XCTAssertEqual(model.current?.clickCount, 1)
        let reopened = try await api.original(imported.id)
        XCTAssertEqual(reopened, originalBytes)
        model.soft = true
        await model.adjustLayer()
        XCTAssertNotNil(model.overlay)
        model.threshold = 0.62
        model.soft = false
        await model.adjustLayer()
        await model.edit(.complete(model.threshold), label: "Complete")
        let accepted = try XCTUnwrap(model.current)
        XCTAssertTrue(accepted.completed)
        XCTAssertEqual(accepted.acceptedThreshold, 0.62)
        await model.export()
        let bytes = try XCTUnwrap(model.exportFile?.data)
        let saved = try await api.approvedMask(imported.id)
        XCTAssertEqual(bytes, saved)
        let labels = try XCTUnwrap(NSBitmapImageRep(data: bytes))
        XCTAssertEqual(labels.pixelsWide, 480)
        XCTAssertEqual(labels.pixelsHigh, 320)
        await model.delete(accepted)
        XCTAssertNil(model.current)
        let remaining = try await api.library()
        XCTAssertTrue(remaining.isEmpty)
        XCTAssertNil(model.error)
    }
}
