import CoreML
import XCTest
@testable import mhp_coreml

/// Tensors as a call sends them and a result gives them, and empty arrays.
final class TensorTests: XCTestCase {
    func samples(_ v: [Float]) -> String { v.withUnsafeBufferPointer { Data(buffer: $0) }.base64EncodedString() }

    func testATensorKeepsItsTypeShapeAndValues() throws {
        for type in ["float16", "float32", "float64", "int32"] {
            let t = try tensor(["t": ["shape": [2, 3], "data_type": type, "data": samples([0, 1, 2, 3, 4, -5])]], "t")
            XCTAssertEqual(t.shape, [2, 3])
            XCTAssertEqual(tensorTypeName(t.dataType), type)
            let o = try XCTUnwrap(out(t) as? JSON)
            XCTAssertEqual(o["data_type"] as? String, type)
            XCTAssertEqual(o["data"] as? String, samples([0, 1, 2, 3, 4, -5]))
        }
    }

    func testATensorWhoseShapeDoesNotHoldItsValuesIsRefused() {
        XCTAssertThrowsError(try tensor(["t": ["shape": [2, 2], "data": samples([1, 2, 3])]], "t"))
        XCTAssertThrowsError(try tensor(["t": ["shape": [0], "data": samples([])]], "t"))
        XCTAssertThrowsError(try tensor(["t": ["shape": [1], "data": samples([1]), "data_type": "int8"]], "t"))
    }

    func testAnEmptyArrayIsAnEmptyArray() {
        XCTAssertEqual((out([Int]()) as? [Any])?.count, 0)
        XCTAssertEqual((out([String]()) as? [Any])?.count, 0)
        XCTAssertEqual(out([Float]()) as? String, "")
    }

    func testBufferSizesAreCountsWhoseProductIsACount() {
        XCTAssertNoThrow(try checkBufferSizes(1600, 20))
        XCTAssertThrowsError(try checkBufferSizes(0, 20))
        XCTAssertThrowsError(try checkBufferSizes(1600, 0))
        XCTAssertThrowsError(try checkBufferSizes(-1600, 20))
        XCTAssertThrowsError(try checkBufferSizes(1600, Int.max))
        XCTAssertThrowsError(try checkBufferSizes(Int(UInt32.max) + 1, 1))
    }
}
