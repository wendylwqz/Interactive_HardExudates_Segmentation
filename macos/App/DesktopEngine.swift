import Foundation
import Combine

struct EngineConfiguration {
    let repository: URL
    let vgg: URL
    let ritm: URL
    let database: URL

    static var installed: EngineConfiguration {
        let home = FileManager.default.homeDirectoryForCurrentUser
        let library = home.appendingPathComponent("Library/Application Support/HardExudates")
        let defaults = UserDefaults.standard
        let buildRoot = Bundle.main.object(forInfoDictionaryKey: "FundusRepository") as? String ?? ""
        let root = defaults.string(forKey: "EngineRepository") ?? buildRoot
        func checkpoint(_ key: String, _ name: String) -> URL {
            if let saved = defaults.string(forKey: key) { return URL(fileURLWithPath: saved) }
            let installed = library.appendingPathComponent("Models/" + name)
            return FileManager.default.fileExists(atPath: installed.path) ? installed
                : home.appendingPathComponent("Downloads/" + name)
        }
        return Self(repository: URL(fileURLWithPath: root).standardizedFileURL,
                    vgg: checkpoint("VGGPath", "VGGUNet_EX.tar"),
                    ritm: checkpoint("RITMPath", "RITM_EX.pth"),
                    database: library.appendingPathComponent("annotations.sqlite3"))
    }
}

@MainActor
final class DesktopEngine: ObservableObject {
    enum Phase: Equatable { case idle, starting, ready, failed(String) }
    @Published private(set) var phase: Phase = .idle
    private var child: Process?
    private var lifetime: Pipe?
    private var sessionDirectory: URL?

    func start(_ config: EngineConfiguration) async throws -> MacProvider {
        guard child == nil else { throw ServiceError(message: "The engine is already running.") }
        phase = .starting
        let files = FileManager.default
        let directory = files.temporaryDirectory.appendingPathComponent("fundus-engine-\(UUID().uuidString)")
        let ready = directory.appendingPathComponent("ready")
        let log = directory.appendingPathComponent("engine.log")
        let process = Process()
        do {
            let python = config.repository.appendingPathComponent(".venv-mac/bin/python")
            guard files.isExecutableFile(atPath: python.path),
                  files.isReadableFile(atPath: config.repository.appendingPathComponent("server/desktop.py").path) else {
                throw ServiceError(message: "Choose the research repository with its .venv-mac environment in Engine setup.")
            }
            for file in [config.vgg, config.ritm] where !files.isReadableFile(atPath: file.path) {
                throw ServiceError(message: "Choose the missing checkpoint in Engine setup: \(file.lastPathComponent)")
            }
            try files.createDirectory(at: directory, withIntermediateDirectories: false, attributes: [.posixPermissions: 0o700])
            sessionDirectory = directory
            guard files.createFile(atPath: log.path, contents: nil) else { throw CocoaError(.fileWriteUnknown) }
            let output = try FileHandle(forWritingTo: log)
            defer { try? output.close() }
            let token = UUID().uuidString + UUID().uuidString
            let pipe = Pipe()
            process.executableURL = python
            process.currentDirectoryURL = config.repository
            process.arguments = ["-m", "server.desktop", "--vgg", config.vgg.path, "--ritm", config.ritm.path,
                                 "--database", config.database.path, "--ready-file", ready.path]
            var environment = ProcessInfo.processInfo.environment
            environment["EX_SERVER_TOKEN"] = token
            environment["PYTHONUNBUFFERED"] = "1"
            process.environment = environment
            process.standardInput = pipe
            process.standardOutput = output
            process.standardError = output
            process.terminationHandler = { [weak self] stopped in
                Task { @MainActor in
                    guard let self, self.child === stopped, self.phase == .ready else { return }
                    self.stop()
                    self.phase = .failed("The local engine stopped. Reopen it to resume your saved work.")
                }
            }
            try process.run()
            child = process
            lifetime = pipe
            let deadline = ContinuousClock.now + .seconds(150)
            while ContinuousClock.now < deadline {
                try Task.checkCancellation()
                guard process.isRunning else {
                    let detail = (try? String(contentsOf: log, encoding: .utf8))?
                        .split(separator: "\n").last(where: { !$0.hasPrefix("INFO:") && !$0.hasPrefix("ERROR:") })
                    throw ServiceError(message: "The local engine could not start. " + (detail.map(String.init) ?? "Check the environment and checkpoint paths."))
                }
                if let text = try? String(contentsOf: ready, encoding: .utf8), let port = UInt16(text), port > 0 {
                    let provider = try MacProvider(address: "http://127.0.0.1:\(port)", token: token)
                    guard try await provider.checkServer() else { throw ServiceError(message: "Update the local inference code.") }
                    phase = .ready
                    return provider
                }
                try await Task.sleep(for: .milliseconds(125))
            }
            throw ServiceError(message: "Timed out loading the local models. Check Engine setup and try again.")
        } catch {
            stop()
            phase = .failed(error.localizedDescription)
            throw error
        }
    }

    func stop() {
        let process = child
        child = nil
        try? lifetime?.fileHandleForWriting.close()
        lifetime = nil
        if let process, process.isRunning { process.terminate() }
        if let directory = sessionDirectory { try? FileManager.default.removeItem(at: directory) }
        sessionDirectory = nil
        phase = .idle
    }
}
