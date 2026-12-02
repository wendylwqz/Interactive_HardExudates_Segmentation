import SwiftUI
import CoreImage
import UniformTypeIdentifiers

import AppKit

struct MaskFile: FileDocument {
    static let readableContentTypes: [UTType] = [.png]
    let data: Data
    init(data: Data) { self.data = data }
    init(configuration: ReadConfiguration) throws {
        guard let bytes = configuration.file.regularFileContents else { throw CocoaError(.fileReadCorruptFile) }
        data = bytes
    }
    func fileWrapper(configuration: WriteConfiguration) throws -> FileWrapper { FileWrapper(regularFileWithContents: data) }
}

@MainActor
final class ReviewModel: ObservableObject {
    @Published private(set) var images: [ImageRecord] = []
    @Published private(set) var current: ImageRecord?
    @Published private(set) var original: NSImage?
    @Published private(set) var overlay: NSImage?
    @Published private(set) var busy: String?
    @Published var error: String?
    @Published var threshold = 0.5
    @Published var soft = false
    @Published var opacity = 0.65
    @Published var positive = true
    @Published var exportFile: MaskFile?
    @Published var exporting = false
    private var provider: (any InferenceProvider)?
    var connected: Bool { provider != nil }

    func openLibrary(using api: MacProvider) async throws {
        let rows = try await api.library()
        clearImage()
        images = rows
        provider = api
    }

    private func perform(_ label: String, _ work: () async throws -> Void) async {
        guard busy == nil else { return }
        busy = label
        defer { busy = nil }
        do { try await work() }
        catch {
            let message = error.localizedDescription
            // A request can commit on the Mac even if the response is lost.
            // Reconcile by reading state, never by repeating the edit.
            if let api = provider, let id = current?.id {
                do {
                    let latest = try await api.record(id)
                    if latest != current || overlay == nil {
                        try await display(latest, api: api)
                    }
                } catch let problem as ServiceError where problem.code == 404 {
                    images.removeAll { $0.id == id }
                    clearImage()
                } catch { /* Keep the last acknowledged revision and show the original error. */ }
            }
            self.error = message
        }
    }

    private func clearImage() {
        current = nil
        original = nil
        overlay = nil
        exportFile = nil
    }

    private func put(_ record: ImageRecord) {
        if let index = images.firstIndex(where: { $0.id == record.id }) { images[index] = record }
        else { images.insert(record, at: 0) }
    }

    private func display(_ record: ImageRecord, api: any InferenceProvider) async throws {
        if current?.id != record.id {
            clearImage()
            threshold = record.acceptedThreshold ?? 0.5
            positive = true
        }
        if let accepted = record.acceptedThreshold { threshold = accepted; soft = false }
        current = record
        put(record)
        overlay = nil
        if original == nil {
            let data = try await api.original(record.id)
            guard let photo = NSImage(data: data) else { throw ServiceError(message: "The original image could not be displayed.") }
            original = photo
        }
        if record.hasMask { try await loadLayer(record, api: api) }
    }

    private func loadLayer(_ record: ImageRecord, api: any InferenceProvider) async throws {
        let data = try await api.layer(record, threshold: threshold, soft: soft)
        overlay = try await OverlayRenderer.tint(data)
    }

    func select(_ id: String) async {
        guard let api = provider else { return }
        await perform("Opening image") { try await self.display(api.record(id), api: api) }
    }

    func refresh() async {
        guard let api = provider else { return }
        await perform("Refreshing library") {
            let rows = try await api.library()
            self.images = rows
            if let id = self.current?.id {
                if let item = rows.first(where: { $0.id == id }) { try await self.display(item, api: api) }
                else { self.clearImage() }
            }
        }
    }

    func importFile(_ file: URL) async {
        guard let api = provider else { return }
        await perform("Importing image") {
            let access = file.startAccessingSecurityScopedResource()
            defer { if access { file.stopAccessingSecurityScopedResource() } }
            if let size = try file.resourceValues(forKeys: [.fileSizeKey]).fileSize, size > 24 * 1024 * 1024 {
                throw ServiceError(message: "The Mac accepts files up to 24 MiB.")
            }
            let data = try Data(contentsOf: file, options: .mappedIfSafe)
            let mime: String
            if data.starts(with: [0x89, 0x50, 0x4e, 0x47]) { mime = "image/png" }
            else if data.starts(with: [0xff, 0xd8]) { mime = "image/jpeg" }
            else { throw ServiceError(message: "Select a JPEG or PNG image.") }
            let record = try await api.upload(data, name: file.lastPathComponent, mime: mime)
            try await self.display(record, api: api)
        }
    }

    func adjustLayer() async {
        guard let record = current, record.hasMask, let api = provider else { return }
        await perform("Updating overlay") {
            self.overlay = nil
            try await self.loadLayer(record, api: api)
        }
    }

    func edit(_ action: ReviewEdit, label: String) async {
        guard let api = provider, let record = current, !record.completed else { return }
        await perform(label) {
            let next = try await api.edit(record, action)
            try await self.display(next, api: api)
        }
    }

    func delete(_ record: ImageRecord) async {
        guard let api = provider else { return }
        await perform("Deleting image") {
            try await api.delete(record)
            self.images.removeAll { $0.id == record.id }
            if self.current?.id == record.id { self.clearImage() }
        }
    }

    func export() async {
        guard let record = current, record.hasMask, let api = provider else { return }
        await perform("Preparing PNG") {
            let data = record.completed ? try await api.approvedMask(record.id)
                                        : try await api.layer(record, threshold: self.threshold, soft: false)
            self.exportFile = MaskFile(data: data)
            self.exporting = true
        }
    }
}

private enum OverlayRenderer {
    // Linear grayscale values drive opacity. Fully black pixels reveal the original.
    static let context = CIContext(options: [.workingColorSpace: NSNull(), .outputColorSpace: NSNull()])
    static func tint(_ data: Data) async throws -> NSImage {
        guard let source = CIImage(data: data, options: [.colorSpace: NSNull()]) else { throw ServiceError(message: "Unreadable overlay.") }
        let image = source.applyingFilter("CIColorMatrix", parameters: [
            "inputRVector": CIVector(x: 0.22, y: 0, z: 0, w: 0),
            "inputGVector": CIVector(x: 1, y: 0, z: 0, w: 0),
            "inputBVector": CIVector(x: 0.75, y: 0, z: 0, w: 0),
            "inputAVector": CIVector(x: 1, y: 0, z: 0, w: 0)])
        guard let cg = context.createCGImage(image, from: image.extent) else { throw ServiceError(message: "Could not render the overlay.") }
        return NSImage(cgImage: cg, size: NSSize(width: cg.width, height: cg.height))
    }
}
