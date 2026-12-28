// Draw the bridge and its two endpoints at each native macOS icon size.
import CoreGraphics
import Foundation
import ImageIO
import UniformTypeIdentifiers

let destination = URL(fileURLWithPath: CommandLine.arguments[1])
let space = CGColorSpace(name: CGColorSpace.sRGB)!

func render(_ size: Int) -> CGImage {
    let canvas = CGContext(data: nil, width: size, height: size, bitsPerComponent: 8, bytesPerRow: 0,
                           space: space, bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!
    let scale = CGFloat(size) / 1024
    canvas.scaleBy(x: scale, y: scale)
    let panel = CGPath(roundedRect: CGRect(x: 100, y: 100, width: 824, height: 824),
                       cornerWidth: 183, cornerHeight: 183, transform: nil)
    canvas.addPath(panel)
    canvas.clip()
    let gradient = CGGradient(colorsSpace: space,
                              colors: [CGColor(red: 0.18, green: 0.38, blue: 0.77, alpha: 1),
                                       CGColor(red: 0.04, green: 0.09, blue: 0.25, alpha: 1)] as CFArray,
                              locations: [0, 1])!
    canvas.drawLinearGradient(gradient, start: CGPoint(x: 310, y: 960), end: CGPoint(x: 714, y: 110),
                              options: [.drawsBeforeStartLocation, .drawsAfterEndLocation])
    canvas.setLineCap(.round)
    canvas.setLineJoin(.round)
    let aqua = CGColor(red: 0.37, green: 1, blue: 0.9, alpha: 1)
    canvas.setStrokeColor(aqua)
    canvas.setLineWidth(48)
    canvas.move(to: CGPoint(x: 292, y: 386))
    canvas.addCurve(to: CGPoint(x: 732, y: 386), control1: CGPoint(x: 292, y: 762),
                    control2: CGPoint(x: 732, y: 762))
    canvas.strokePath()
    canvas.setLineWidth(28)
    for x in [410, 512, 614] {
        canvas.move(to: CGPoint(x: x, y: 392))
        canvas.addLine(to: CGPoint(x: x, y: x == 512 ? 640 : 615))
    }
    canvas.strokePath()
    canvas.setStrokeColor(CGColor(gray: 1, alpha: 1))
    canvas.setLineWidth(54)
    canvas.move(to: CGPoint(x: 225, y: 386))
    canvas.addLine(to: CGPoint(x: 799, y: 386))
    canvas.strokePath()
    canvas.setFillColor(CGColor(gray: 1, alpha: 1))
    for x in [292, 732] {
        canvas.fillEllipse(in: CGRect(x: x - 54, y: 332, width: 108, height: 108))
    }
    return canvas.makeImage()!
}

let sizes = [16, 32, 64, 128, 256, 512, 1024]
let output = CGImageDestinationCreateWithURL(destination as CFURL, UTType.icns.identifier as CFString,
                                              sizes.count, nil)!
for size in sizes { CGImageDestinationAddImage(output, render(size), nil) }
precondition(CGImageDestinationFinalize(output))
