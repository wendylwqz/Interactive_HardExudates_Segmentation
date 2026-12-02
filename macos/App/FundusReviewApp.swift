import AppKit
import SwiftUI
import UniformTypeIdentifiers

@MainActor
final class DesktopDelegate: NSObject, NSApplicationDelegate {
    let engine = DesktopEngine()
    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool { true }
    func applicationWillTerminate(_ notification: Notification) { engine.stop() }
}

@main
struct FundusReviewApp: App {
    @NSApplicationDelegateAdaptor(DesktopDelegate.self) private var delegate

    var body: some Scene {
        Window("Fundus Review", id: "library") {
            DesktopReview(engine: delegate.engine)
        }
        .defaultSize(width: 1160, height: 760)
        .commands { SidebarCommands() }
    }
}

private enum Decision: Identifiable {
    case delete(ImageRecord), reset(ImageRecord), complete(ImageRecord, Double)
    var id: String {
        switch self {
        case .delete(let r): return "delete-" + r.id
        case .reset(let r): return "reset-" + r.id
        case .complete(let r, _): return "complete-" + r.id
        }
    }
}

struct DesktopReview: View {
    @ObservedObject var engine: DesktopEngine
    @StateObject private var model = ReviewModel()
    @State private var configuration = false
    @State private var decision: Decision?
    @State private var zoom: ZoomRequest?
    @State private var opening = false
    @State private var startupError: String?

    private var available: Bool { engine.phase == .ready && model.connected && !opening }
    private var editable: Bool { available && model.busy == nil }

    var body: some View {
        NavigationSplitView {
            VStack(alignment: .leading, spacing: 0) {
                HStack {
                    Text("Image library").font(.headline)
                    Spacer()
                    Button { Task { await model.refresh() } } label: { Image(systemName: "arrow.clockwise") }
                        .buttonStyle(.borderless).help("Refresh library").accessibilityLabel("Refresh library")
                }.padding()
                List(model.images, selection: Binding<String?>(get: { model.current?.id }, set: { id in
                    if let id, id != model.current?.id { Task { await model.select(id) } }
                })) { row in
                    HStack(spacing: 9) {
                        Image(systemName: row.completed ? "checkmark.circle.fill" : "photo")
                            .foregroundStyle(row.completed ? Color.teal : .secondary)
                        VStack(alignment: .leading, spacing: 3) {
                            Text(row.title).lineLimit(1)
                            Text(row.statusLabel).font(.caption).foregroundStyle(.secondary)
                        }
                    }.padding(.vertical, 4).tag(row.id)
                        .contextMenu { Button("Delete image…", role: .destructive) { decision = .delete(row) } }
                }
                Divider()
                Button { chooseImage() } label: {
                    Label("Import image…", systemImage: "plus").frame(maxWidth: .infinity)
                }.keyboardShortcut("o").padding(12)
            }.disabled(!editable)
                .navigationSplitViewColumnWidth(min: 190, ideal: 220, max: 340)
        } detail: {
            if available {
                if let item = model.current { review(item) } else {
                    ContentUnavailableView {
                        Label("Fundus Review", systemImage: "eye")
                    } description: {
                        Text(model.images.isEmpty ? "Import a retinal image to start annotating." : "Select an image from your library.")
                    } actions: {
                        Button("Import image…") { chooseImage() }.buttonStyle(.borderedProminent)
                            .disabled(!editable)
                    }
                }
            } else { engineStatus }
        }
        .frame(minWidth: 860, minHeight: 570)
        .tint(.teal)
        .toolbar {
            ToolbarItemGroup {
                if let item = model.current, available {
                    Button { Task { await model.export() } } label: { Label("Export mask…", systemImage: "square.and.arrow.up") }
                        .help("Export mask as PNG").disabled(!editable || !item.hasMask)
                    Button { decision = .delete(item) } label: { Label("Delete image…", systemImage: "trash") }
                        .help("Delete this image and its annotations").disabled(!editable)
                }
                Button { configuration = true } label: { Label("Engine setup", systemImage: "gearshape") }
                    .help("Local engine files").disabled(opening || model.busy != nil)
            }
        }
        .task {
            // Hosted tests start their own engine and temporary archive.
            if !Bundle.allBundles.contains(where: { $0.bundleURL.pathExtension == "xctest" }) &&
                ProcessInfo.processInfo.environment["XCTestConfigurationFilePath"] == nil {
                await openEngine()
            }
        }
        .sheet(isPresented: $configuration) {
            EngineSetup { configuration = false; Task { await openEngine() } }
        }
        .alert(item: $decision, content: confirmation)
        .alert("Review error", isPresented: Binding(get: { model.error != nil }, set: { if !$0 { model.error = nil } })) {
            Button("OK") { model.error = nil }
            Button("Refresh library") { model.error = nil; Task { await model.refresh() } }
        } message: { Text(model.error ?? "") }
        .fileExporter(isPresented: $model.exporting, document: model.exportFile, contentType: .png,
                      defaultFilename: (model.current?.title ?? "annotation") + "-mask") { result in
            if case .failure(let error) = result, (error as NSError).code != NSUserCancelledError {
                model.error = error.localizedDescription
            }
        }
    }

    @ViewBuilder private var engineStatus: some View {
        if case .failed(let message) = engine.phase {
            startupProblem(message)
        } else if let startupError {
            startupProblem(startupError)
        } else {
            VStack(spacing: 12) { ProgressView(); Text("Opening local image library…"); Text("Loading VGG U-Net and RITM").font(.caption).foregroundStyle(.secondary) }
        }
    }

    private func startupProblem(_ message: String) -> some View {
        ContentUnavailableView {
            Label("Local engine unavailable", systemImage: "externaldrive.badge.exclamationmark")
        } description: { Text(message).textSelection(.enabled) } actions: {
            Button("Retry") { Task { await openEngine() } }
            Button("Engine setup…") { configuration = true }
        }
    }

    private func openEngine() async {
        guard !opening else { return }
        opening = true
        defer { opening = false }
        engine.stop()
        startupError = nil
        do {
            let api = try await engine.start(.installed)
            try await model.openLibrary(using: api)
        } catch {
            startupError = error.localizedDescription
            engine.stop()
        }
    }

    private func chooseImage() {
        let panel = NSOpenPanel()
        panel.allowedContentTypes = [.jpeg, .png]
        panel.allowsMultipleSelection = false
        panel.message = "Import a retinal JPEG or PNG into the local library."
        if panel.runModal() == .OK, let url = panel.url { Task { await model.importFile(url) } }
    }

    private func review(_ item: ImageRecord) -> some View {
        VStack(alignment: .leading, spacing: 0) {
            VStack(alignment: .leading, spacing: 4) {
                Text(item.title).font(.title2.weight(.semibold)).lineLimit(1)
                Text("\(item.originalSize.width) × \(item.originalSize.height)  ·  \(item.statusLabel)")
                    .font(.subheadline).foregroundStyle(.secondary)
            }.padding()
            Divider()
            HStack(spacing: 0) {
                ZStack(alignment: .bottomTrailing) {
                    if let photo = model.original {
                        ReviewCanvas(photo: photo, overlay: model.overlay, opacity: model.opacity, image: item, request: zoom) { x, y in
                            guard editable, item.hasMask, model.overlay != nil, !item.completed else { return }
                            Task { await model.edit(.feedback(x, y, model.positive), label: "Refining prediction") }
                        }
                    } else { Color.black }
                    HStack(spacing: 10) {
                        Button { zoom = ZoomRequest(action: .farther) } label: { Image(systemName: "minus.magnifyingglass") }.help("Zoom out")
                        Button("Fit") { zoom = ZoomRequest(action: .fit) }.help("Fit whole image")
                        Button { zoom = ZoomRequest(action: .closer) } label: { Image(systemName: "plus.magnifyingglass") }.help("Zoom in")
                    }.buttonStyle(.borderless).padding(8).background(.regularMaterial, in: Capsule()).padding(12)
                }.frame(maxWidth: .infinity, maxHeight: .infinity)
                Divider()
                ScrollView {
                    VStack(alignment: .leading, spacing: 16) {
                        Text("Annotation").font(.headline)
                        if item.completed {
                            Label("Ground truth saved", systemImage: "checkmark.seal.fill").foregroundStyle(.teal)
                        } else if !item.hasMask {
                            Button("Run automatic segmentation") { Task { await model.edit(.automatic, label: "Running VGG U-Net") } }
                                .buttonStyle(.borderedProminent)
                        } else {
                            Picker("Correction", selection: $model.positive) {
                                Text("Add").tag(true); Text("Remove").tag(false)
                            }.pickerStyle(.segmented)
                            Text("Click to correct. Drag to pan or pinch to zoom.").font(.caption).foregroundStyle(.secondary)
                            HStack {
                                Button("Undo") { Task { await model.edit(.undo, label: "Restoring prediction") } }.keyboardShortcut("z")
                                Button("Reset…") { decision = .reset(item) }
                            }.disabled(item.clickCount == 0)
                        }
                        if item.hasMask {
                            Divider()
                            Text("Overlay").font(.headline)
                            Picker("Display", selection: $model.soft) {
                                Text("Mask").tag(false); Text("Probability").tag(true)
                            }.pickerStyle(.segmented).labelsHidden().disabled(item.completed)
                                .onChange(of: model.soft) { _, _ in Task { await model.adjustLayer() } }
                            VStack(alignment: .leading) {
                                Text("Threshold  \(model.threshold, specifier: "%.2f")").monospacedDigit()
                                Slider(value: $model.threshold, in: 0...1, step: 0.01) { editing in
                                    if !editing { Task { await model.adjustLayer() } }
                                }.accessibilityLabel("Threshold")
                            }.disabled(item.completed || model.soft)
                            VStack(alignment: .leading) {
                                Text("Opacity  \(Int((model.opacity * 100).rounded()))%").monospacedDigit()
                                Slider(value: $model.opacity, in: 0...1).accessibilityLabel("Opacity")
                            }
                            if !item.completed {
                                Divider()
                                Button("Complete annotation…") { decision = .complete(item, model.threshold) }
                                    .buttonStyle(.borderedProminent).disabled(model.overlay == nil)
                            }
                        }
                    }.padding(16).frame(maxWidth: .infinity, alignment: .leading)
                        .disabled(!editable)
                    if let busy = model.busy { ProgressView(busy).controlSize(.small).padding() }
                }.frame(width: 225)
            }
        }
    }

    private func confirmation(_ action: Decision) -> Alert {
        switch action {
        case .delete(let item):
            return Alert(title: Text("Delete image?"), message: Text("Permanently delete “\(item.title)”, its predictions and any saved ground truth from this Mac?"),
                         primaryButton: .destructive(Text("Delete permanently")) { Task { await model.delete(item) } }, secondaryButton: .cancel())
        case .reset(let item):
            return Alert(title: Text("Reset corrections?"), message: Text("Start “\(item.title)” again from the automatic prediction."),
                         primaryButton: .destructive(Text("Reset")) { Task { await model.edit(.automatic, label: "Running VGG U-Net") } }, secondaryButton: .cancel())
        case let .complete(item, threshold):
            return Alert(title: Text("Complete annotation?"), message: Text("Save the ground truth for “\(item.title)” at threshold \(threshold.formatted(.number.precision(.fractionLength(2))))?"),
                         primaryButton: .default(Text("Save ground truth")) { Task { await model.edit(.complete(threshold), label: "Saving ground truth") } }, secondaryButton: .cancel())
        }
    }
}

private struct EngineSetup: View {
    @Environment(\.dismiss) private var dismiss
    @State private var root = EngineConfiguration.installed.repository
    @State private var vgg = EngineConfiguration.installed.vgg
    @State private var ritm = EngineConfiguration.installed.ritm
    let apply: () -> Void

    var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            Text("Local engine files").font(.title2.weight(.semibold))
            fileRow("Research repository", url: $root, folder: true)
            fileRow("VGG U-Net checkpoint", url: $vgg)
            fileRow("RITM checkpoint", url: $ritm)
            Divider()
            HStack {
                Spacer()
                Button("Cancel") { dismiss() }.keyboardShortcut(.cancelAction)
                Button("Apply and reload") {
                    let defaults = UserDefaults.standard
                    defaults.set(root.path, forKey: "EngineRepository")
                    defaults.set(vgg.path, forKey: "VGGPath")
                    defaults.set(ritm.path, forKey: "RITMPath")
                    apply()
                }.keyboardShortcut(.defaultAction)
            }
        }.padding(24).frame(width: 510)
    }

    private func fileRow(_ label: String, url: Binding<URL>, folder: Bool = false) -> some View {
        HStack {
            VStack(alignment: .leading, spacing: 3) {
                Text(label).font(.headline)
                Text(url.wrappedValue.path).lineLimit(2).font(.caption).foregroundStyle(.secondary).textSelection(.enabled)
            }
            Spacer()
            Button("Choose…") {
                let panel = NSOpenPanel()
                panel.canChooseDirectories = folder
                panel.canChooseFiles = !folder
                if panel.runModal() == .OK, let selected = panel.url { url.wrappedValue = selected }
            }
        }
    }
}
