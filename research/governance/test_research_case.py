import json
from pathlib import Path
import tempfile
import unittest

from research_case import OWNERS, artifact, create, validate, write_new


class ResearchCaseTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.case = create("test-case", "Does the mechanism improve the frozen outcome?")

    def record(self, name, actor=None, **fields):
        target = self.root / (name + ".txt")
        target.write_text(name, encoding="utf-8")
        result = artifact(target, self.root)
        self.case["stages"][name] = dict(
            role=OWNERS[name], actor=actor or name, finding="Recorded evidence",
            artifacts=[result], **fields,
        )
        return result["sha256"]

    def completed(self):
        self.case.update(status="APPROVED", execution_status="COMPLETE",
                         evidence_level="DEVELOPMENT", data_boundary="Held-out closed")
        hashes = [self.record(stage) for stage in (
            "question", "prior_art", "hypothesis", "implementation", "contract", "execution_audit"
        )]
        self.record("promotion_review", outcome="APPROVED", reviewed_sha256=hashes)

    def test_new_record_and_no_overwrite(self):
        path = self.root / "case.json"
        write_new(path, self.case)
        self.assertEqual(validate(json.loads(path.read_bytes()), self.root)["next_stage"], "question")
        with self.assertRaises(FileExistsError):
            write_new(path, self.case)

    def test_early_rejection_preserves_not_run(self):
        question = self.record("question")
        self.record("promotion_review", outcome="FAILED", reviewed_sha256=[question])
        self.case["status"] = "FAILED"
        result = validate(self.case, self.root)
        self.assertEqual(result["execution_status"], "NOT_RUN")
        self.assertEqual(result["next_stage"], "delivery")

    def test_valid_promotion_and_delivery(self):
        self.completed()
        self.record("delivery")
        self.assertIsNone(validate(self.case, self.root)["next_stage"])

    def test_reviewer_cannot_be_proposer_or_executor(self):
        self.completed()
        for actor in (" QUESTION ", "implementation", "contract", "execution_audit"):
            with self.subTest(actor=actor):
                self.case["stages"]["promotion_review"]["actor"] = actor
                with self.assertRaisesRegex(ValueError, "independent reviewer"):
                    validate(self.case, self.root)

    def test_reject_replaced_evidence_or_stale_review(self):
        self.completed()
        path = self.root / "contract.txt"
        path.write_text("Revised contract", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            validate(self.case, self.root)
        self.case["stages"]["contract"]["artifacts"] = [artifact(path, self.root)]
        with self.assertRaisesRegex(ValueError, "review must bind current contract"):
            validate(self.case, self.root)

    def test_correctness_or_hold_cannot_approve_promotion(self):
        self.completed()
        self.case["evidence_level"] = "CORRECTNESS"
        with self.assertRaisesRegex(ValueError, "correctness checks alone"):
            validate(self.case, self.root)
        self.case.update(execution_status="HOLD", evidence_level="DEVELOPMENT")
        with self.assertRaisesRegex(ValueError, "completed execution"):
            validate(self.case, self.root)

    def test_missing_chain_and_artifact_escape(self):
        self.completed()
        del self.case["stages"]["hypothesis"]
        with self.assertRaisesRegex(ValueError, "evidence chain"):
            validate(self.case, self.root)
        self.case = create("test-case", "Which step removed the solution?")
        self.record("question")
        self.case["stages"]["question"]["artifacts"][0]["path"] = "../external"
        with self.assertRaisesRegex(ValueError, "workspace-relative"):
            validate(self.case, self.root)


if __name__ == "__main__":
    unittest.main()
