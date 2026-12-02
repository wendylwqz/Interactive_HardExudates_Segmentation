import AppKit
import SwiftUI

struct ZoomRequest: Equatable {
    enum Action { case closer, farther, fit }
    let action: Action
    let id = UUID()
}

struct ReviewCanvas: NSViewRepresentable {
    let photo: NSImage
    let overlay: NSImage?
    let opacity: Double
    let image: ImageRecord
    let request: ZoomRequest?
    let click: (Int, Int) -> Void

    func makeNSView(context: Context) -> FundusCanvas { FundusCanvas() }
    func updateNSView(_ view: FundusCanvas, context: Context) {
        view.setImage(photo, record: image)
        view.overlay = overlay
        view.opacity = opacity
        view.click = click
        if let request, view.lastZoom != request.id {
            view.lastZoom = request.id
            view.applyZoom(request.action)
        }
        view.needsDisplay = true
    }
}

final class FundusCanvas: NSView {
    override var isFlipped: Bool { true }
    override var acceptsFirstResponder: Bool { true }
    override func acceptsFirstMouse(for event: NSEvent?) -> Bool { true }
    private var photo: NSImage?
    private var image: ImageRecord?
    var overlay: NSImage?
    var opacity = 0.65
    var click: ((Int, Int) -> Void)?
    var lastZoom: UUID?

    private var zoom: CGFloat = 1
    private var pan = CGPoint.zero
    private var down: CGPoint?
    private var initialPan = CGPoint.zero
    private var dragged = false

    func setImage(_ photo: NSImage, record: ImageRecord) {
        if image?.id != record.id { zoom = 1; pan = .zero; down = nil }
        self.photo = photo
        image = record
        setAccessibilityElement(true)
        setAccessibilityRole(.image)
        setAccessibilityLabel("Retinal image")
    }

    var imageRect: CGRect {
        guard let dimensions = image?.originalSize, dimensions.width > 0, dimensions.height > 0 else { return .zero }
        let width = CGFloat(dimensions.width), height = CGFloat(dimensions.height)
        let scale = min(bounds.width / width, bounds.height / height) * zoom
        let size = CGSize(width: width * scale, height: height * scale)
        let dx = max(0, (size.width - bounds.width) / 2)
        let dy = max(0, (size.height - bounds.height) / 2)
        let center = CGPoint(x: bounds.midX + min(dx, max(-dx, pan.x)), y: bounds.midY + min(dy, max(-dy, pan.y)))
        return CGRect(x: center.x - size.width / 2, y: center.y - size.height / 2, width: size.width, height: size.height)
    }

    func gridPoint(at p: CGPoint) -> (Int, Int)? {
        guard let grid = image?.workingSize else { return nil }
        let r = imageRect
        guard bounds.contains(p), r.width > 0, r.height > 0,
              p.x >= r.minX, p.x < r.maxX, p.y >= r.minY, p.y < r.maxY else { return nil }
        return (Int(floor((p.x-r.minX) / r.width * CGFloat(grid.width))),
                Int(floor((p.y-r.minY) / r.height * CGFloat(grid.height))))
    }

    override func draw(_ dirtyRect: NSRect) {
        NSColor(calibratedRed: 0.035, green: 0.055, blue: 0.065, alpha: 1).setFill()
        dirtyRect.fill()
        let r = imageRect
        photo?.draw(in: r, from: .zero, operation: .sourceOver, fraction: 1, respectFlipped: true, hints: nil)
        overlay?.draw(in: r, from: .zero, operation: .sourceOver, fraction: opacity, respectFlipped: true,
                      hints: [.interpolation: NSImageInterpolation.none.rawValue])
        guard let image, !image.completed else { return }
        for point in image.clicks ?? [] {
            let x = r.minX + (CGFloat(point.x) + 0.5) * r.width / CGFloat(image.workingSize.width)
            let y = r.minY + (CGFloat(point.y) + 0.5) * r.height / CGFloat(image.workingSize.height)
            let mark = NSBezierPath()
            mark.move(to: CGPoint(x: x-5, y: y)); mark.line(to: CGPoint(x: x+5, y: y))
            if point.positive { mark.move(to: CGPoint(x: x, y: y-5)); mark.line(to: CGPoint(x: x, y: y+5)) }
            NSColor.black.setStroke(); mark.lineWidth = 4; mark.stroke()
            (point.positive ? NSColor.white : NSColor.systemOrange).setStroke()
            mark.lineWidth = 2; mark.stroke()
        }
    }

    func scale(by factor: CGFloat, around p: CGPoint) {
        let old = imageRect
        guard old.width > 0, old.height > 0 else { return }
        let next = min(16, max(1, zoom * factor))
        let ratio = next / zoom
        zoom = next
        pan.x = p.x - bounds.midX + (old.midX-p.x) * ratio
        pan.y = p.y - bounds.midY + (old.midY-p.y) * ratio
        constrainPan()
    }

    private func constrainPan() {
        let r = imageRect
        pan = CGPoint(x: r.midX - bounds.midX, y: r.midY - bounds.midY)
        needsDisplay = true
    }

    func applyZoom(_ action: ZoomRequest.Action) {
        switch action {
        case .closer: scale(by: 1.5, around: CGPoint(x: bounds.midX, y: bounds.midY))
        case .farther: scale(by: 1/1.5, around: CGPoint(x: bounds.midX, y: bounds.midY))
        case .fit: zoom = 1; pan = .zero; needsDisplay = true
        }
    }

    override func magnify(with event: NSEvent) {
        scale(by: 1 + event.magnification, around: convert(event.locationInWindow, from: nil))
    }

    override func scrollWheel(with event: NSEvent) {
        if event.modifierFlags.contains(.command) {
            scale(by: exp(event.scrollingDeltaY * 0.012), around: convert(event.locationInWindow, from: nil))
        } else {
            pan.x += event.scrollingDeltaX
            pan.y += event.scrollingDeltaY
            constrainPan()
        }
    }

    override func mouseDown(with event: NSEvent) {
        down = convert(event.locationInWindow, from: nil)
        initialPan = pan
        dragged = false
    }
    override func mouseDragged(with event: NSEvent) {
        guard let down else { return }
        let p = convert(event.locationInWindow, from: nil)
        guard dragged || hypot(p.x-down.x, p.y-down.y) >= 3 else { return }
        dragged = true
        pan = CGPoint(x: initialPan.x + p.x-down.x, y: initialPan.y + p.y-down.y)
        constrainPan()
    }
    override func mouseUp(with event: NSEvent) {
        defer { down = nil }
        guard down != nil, !dragged, let (x,y) = gridPoint(at: convert(event.locationInWindow, from: nil)) else { return }
        click?(x,y)
    }
}
