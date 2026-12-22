import XCTest
@testable import mhp_coreml

/// A call's result stays the call's when its temporary folder cannot be
/// removed: the failure is reported instead.
final class TemporaryFolderTests: XCTestCase {
    struct Failed: Error {}

    func testAResultIsKeptWhenTheFolderCannotBeRemoved() throws {
        var reported: [String] = []
        let kept = keepingResult(.success(42), removing: { throw Failed() }, reporting: { reported.append($0) })
        XCTAssertEqual(try kept.get(), 42)
        XCTAssertEqual(reported.count, 1)
    }

    func testAnErrorIsKeptWhenTheFolderCannotBeRemoved() {
        var reported: [String] = []
        let kept: Result<Int, Error> = keepingResult(.failure(HelperError("the call failed")), removing: { throw Failed() }, reporting: { reported.append($0) })
        XCTAssertThrowsError(try kept.get()) { XCTAssertEqual("\($0)", "\(HelperError("the call failed"))") }
        XCTAssertEqual(reported.count, 1)
    }

    func testTheFolderIsRemovedAndNothingReported() throws {
        var removed = false
        var reported: [String] = []
        let kept = keepingResult(.success("x"), removing: { removed = true }, reporting: { reported.append($0) })
        XCTAssertEqual(try kept.get(), "x")
        XCTAssertTrue(removed)
        XCTAssertEqual(reported, [])
    }
}
