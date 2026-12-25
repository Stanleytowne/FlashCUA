// Encode repository frames with the Live VideoToolbox path. No screen access.
import Foundation
import ImageIO
import CoreVideo
import CoreGraphics

let size = (ProcessInfo.processInfo.environment["FC_SIZE"] ?? "1280x736").split(separator:"x").compactMap { Int($0) }
precondition(size.count == 2 && size.allSatisfy { $0 > 0 && $0 <= 4096 && $0 % 32 == 0 })
let w = size[0], h = size[1]
// Closed-loop fixture. The next center arrives only after the previous
// action. No screen capture, mouse events, fonts, or external assets.
if CommandLine.arguments[1] == "--targets" {
    let enc = Video(w, h, quality: 0.75, full: true, real: false)!
    var count = 0
    let output = FileHandle.standardOutput
    output.write(Data("READY\n".utf8))
    while let line = readLine() {
        let center = line.split(separator: " ").compactMap { Double($0) }
        precondition(center.count == 2)
        autoreleasepool {
            var buffer: CVPixelBuffer?
            let attrs = [kCVPixelBufferIOSurfacePropertiesKey: [:]] as CFDictionary
            CVPixelBufferCreate(nil, w, h, kCVPixelFormatType_32BGRA, attrs, &buffer)
            let b = buffer!
            CVPixelBufferLockBaseAddress(b, [])
            let ctx = CGContext(data: CVPixelBufferGetBaseAddress(b), width: w, height: h,
                                bitsPerComponent: 8, bytesPerRow: CVPixelBufferGetBytesPerRow(b),
                                space: CGColorSpaceCreateDeviceRGB(),
                                bitmapInfo: CGImageAlphaInfo.premultipliedFirst.rawValue |
                                            CGBitmapInfo.byteOrder32Little.rawValue)!
            ctx.scaleBy(x: CGFloat(w)/1280, y: CGFloat(h)/736)
            ctx.setFillColor(red: 35/255, green: 95/255, blue: 154/255, alpha: 1)
            ctx.fill(CGRect(x: 0, y: 0, width: 1280, height: 736))
            for (i,radius) in [32.0, 27.0, 20.0, 13.0].enumerated() {
                if i % 2 == 0 { ctx.setFillColor(gray: 1, alpha: 1) }
                else { ctx.setFillColor(red: 234/255, green: 89/255, blue: 62/255, alpha: 1) }
                ctx.fillEllipse(in: CGRect(x: center[0]-radius, y: 736-center[1]-radius,
                                           width: 2*radius, height: 2*radius))
            }
            CVPixelBufferUnlockBaseAddress(b, [])
            guard let payload = enc.encode(b, alone: count == 0) else { fatalError("HEVC failed") }
            var size = UInt32(payload.count).littleEndian
            output.write(Data(bytes: &size, count: 4))
            output.write(payload)
            count += 1
        }
    }
    exit(0)
}
var video: Video?
let dst = URL(fileURLWithPath: CommandLine.arguments[1], isDirectory: true)
try FileManager.default.createDirectory(at: dst, withIntermediateDirectories: true)
for (index, name) in CommandLine.arguments.dropFirst(2).enumerated() {
    try autoreleasepool {
        let key = name.hasSuffix("screen-0000.png")
        if key { video = Video(w,h,quality:0.75,full:true,real:false) }
        let source = CGImageSourceCreateWithURL(URL(fileURLWithPath:name) as CFURL,nil)!
        let img = CGImageSourceCreateImageAtIndex(source,0,nil)!
        var p: CVPixelBuffer?
        let attrs = [kCVPixelBufferIOSurfacePropertiesKey: [:]] as CFDictionary
        CVPixelBufferCreate(nil,w,h,kCVPixelFormatType_32BGRA,attrs,&p)
        let b = p!
        CVPixelBufferLockBaseAddress(b,[])
        let ctx = CGContext(data:CVPixelBufferGetBaseAddress(b),width:w,height:h,bitsPerComponent:8,
                          bytesPerRow:CVPixelBufferGetBytesPerRow(b),space:CGColorSpaceCreateDeviceRGB(),
                          bitmapInfo:CGImageAlphaInfo.premultipliedFirst.rawValue | CGBitmapInfo.byteOrder32Little.rawValue)!
        ctx.draw(img,in:CGRect(x:0,y:0,width:w,height:h))
        CVPixelBufferUnlockBaseAddress(b,[])
        let t = DispatchTime.now().uptimeNanoseconds
        guard let data = video?.encode(b,alone:key) else { fatalError("HEVC encoding failed") }
        let dt = Double(DispatchTime.now().uptimeNanoseconds-t)/1e6
        try data.write(to:dst.appendingPathComponent(String(format:"%03d.hevc",index)))
        print(index,data.count,dt,key)
    }
}
