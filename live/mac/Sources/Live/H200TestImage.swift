import AppKit
import CoreVideo

/// A local, single-frame pointing exercise. Only a rendered image and the instruction go over SSH.
enum H200TestImage {
    static let centers = [CGPoint(x: 913, y: 217), CGPoint(x: 287, y: 529)]
    static let prompts = [
        "点击蓝色背景上红白圆靶的中心。只点击一次。",
        "Click the center of the red and white bullseye. Only click once."
    ]

    static func make(_ index: Int) -> CVPixelBuffer? {
        var pixel: CVPixelBuffer?
        let attrs = [kCVPixelBufferIOSurfacePropertiesKey: [:]] as CFDictionary
        CVPixelBufferCreate(nil, Eyes.w, Eyes.h, kCVPixelFormatType_32BGRA, attrs, &pixel)
        guard let b = pixel else { return nil }
        CVPixelBufferLockBaseAddress(b, [])
        defer { CVPixelBufferUnlockBaseAddress(b, []) }
        guard let ctx = CGContext(data: CVPixelBufferGetBaseAddress(b), width: Eyes.w, height: Eyes.h,
                                  bitsPerComponent: 8, bytesPerRow: CVPixelBufferGetBytesPerRow(b),
                                  space: CGColorSpaceCreateDeviceRGB(),
                                  bitmapInfo: CGImageAlphaInfo.premultipliedFirst.rawValue |
                                              CGBitmapInfo.byteOrder32Little.rawValue) else { return nil }
        ctx.scaleBy(x: CGFloat(Eyes.w) / 1280, y: CGFloat(Eyes.h) / 736)
        ctx.setFillColor(red: 35/255, green: 95/255, blue: 154/255, alpha: 1)
        ctx.fill(CGRect(x: 0, y: 0, width: 1280, height: 736))
        let center = centers[index]
        for (i, radius) in [32.0, 27.0, 20.0, 13.0].enumerated() {
            if i % 2 == 0 { ctx.setFillColor(gray: 1, alpha: 1) }
            else { ctx.setFillColor(red: 234/255, green: 89/255, blue: 62/255, alpha: 1) }
            ctx.fillEllipse(in: CGRect(x: center.x - radius, y: 736 - center.y - radius,
                                       width: 2 * radius, height: 2 * radius))
        }
        return b
    }

    static func error(_ reply: String, _ index: Int) -> Double? {
        var reader = RilReader()
        let steps = reader.feed(Substring(reply))
        guard steps.count == 1, case .event("click", let a, _) = steps[0],
              a.count == 2, let x = Double(a[0]), let y = Double(a[1]),
              (0...1279).contains(x), (0...735).contains(y) else { return nil }
        let point = centers[index]
        return hypot(x - point.x, y - point.y)
    }
}
