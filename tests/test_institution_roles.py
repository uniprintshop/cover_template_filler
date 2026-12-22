import json
import unittest
from pathlib import Path
from unittest.mock import patch

import thesis_cover_watch as watch
from cover_extract import CoverEvidence, EvidenceBlock, LogoImage
from cover_fields import can_stamp
from reliability_suite import assess


class InstitutionRoleTests(unittest.TestCase):
    def vision_cfg(self):
        return {
            "model": {"backend": "ollama", "name": "test", "host": "http://model"},
            "universities": [
                {"id": "bergische-ihk", "aliases": ["bergische ihk"], "template": "Bergische_IHK.upf"},
                {"id": "wuppertal", "aliases": ["universität wuppertal", "bergische universität wuppertal", "wuppertal"],
                 "template": "Wuppertal_universität.upf"},
            ],
        }

    def vision_fields(self):
        return {
            "risks": ["university_not_on_cover", "university_conflicting_name"],
            "university_id": "bergische-ihk", "university_raw": "bergische-ihk",
            "university_matches": [{"id": "bergische-ihk", "conflicting_name": "universität wuppertal"}],
            "author": "Dilara Tanriverdi", "year": "2026", "notes": [],
            "institution_notes": ["Original conflict"], "ok_to_stamp": False,
        }

    def test_logo_only_vision_corrects_a_conflict_without_ocr_in_the_prompt(self):
        cover = "Bergische Universität Wuppertal\nDilara Tanriverdi\n2026"
        logo = LogoImage(1, "upper image", "aW1hZ2U=")
        answer = json.dumps({"university": "wuppertal", "institution_status": "identified"})
        with patch.object(watch, "extract_logo_images", return_value=[logo]), \
                patch.object(watch, "call_ollama", return_value=answer) as backend:
            result, used = watch._rescue_university_from_vision(Path("unused.pdf"), cover, self.vision_cfg(), self.vision_fields())
        self.assertTrue(used)
        self.assertTrue(result["ok_to_stamp"])
        self.assertEqual(result["university_id"], "wuppertal")
        self.assertNotIn("university_conflicting_name", result["risks"])
        self.assertIn("corrected", " ".join(result["notes"]))
        self.assertEqual(backend.call_args.kwargs["images"], ["aW1hZ2U="])
        self.assertNotIn("Dilara", backend.call_args.args[2])
        self.assertNotIn("Bergische Universität Wuppertal\n", backend.call_args.args[2])

    def test_logo_vision_pick_must_still_be_grounded_on_cover_evidence(self):
        fields = self.vision_fields()
        fields.update(risks=["no_university_on_cover"], university_id="", university_raw="", university_matches=[])
        logo = LogoImage(1, "upper image", "aW1hZ2U=")
        answer = json.dumps({"university": "wuppertal", "institution_status": "identified"})
        with patch.object(watch, "extract_logo_images", return_value=[logo]), \
                patch.object(watch, "call_ollama", return_value=answer):
            result, used = watch._rescue_university_from_vision(Path("unused.pdf"), "Masterarbeit\n2026", self.vision_cfg(), fields)
        self.assertTrue(used)
        self.assertFalse(result["ok_to_stamp"])
        self.assertIn("university_not_on_cover", result["risks"])

    def test_different_logo_vision_answers_remain_ambiguous(self):
        fields = self.vision_fields()
        logos = [LogoImage(1, "upper image", "dXBwZXI="), LogoImage(1, "lower image", "bG93ZXI=")]
        answers = [
            json.dumps({"university": "wuppertal", "institution_status": "identified"}),
            json.dumps({"university": "bergische-ihk", "institution_status": "identified"}),
        ]
        with patch.object(watch, "extract_logo_images", return_value=logos), \
                patch.object(watch, "call_ollama", side_effect=answers) as backend:
            result, used = watch._rescue_university_from_vision(Path("unused.pdf"), "Cover", self.vision_cfg(), fields)
        self.assertTrue(used)
        self.assertEqual(backend.call_count, 2)
        self.assertFalse(result["ok_to_stamp"])
        self.assertEqual(result["university_id"], "")
        self.assertIn("university_ambiguous", result["risks"])

    def test_ocr_cannot_publish_an_explicitly_ambiguous_answer(self):
        fields = {"risks": ["no_university_on_cover"], "university_id": "",
                  "author": "Nora Seidel", "year": "2026", "notes": []}
        evidence = CoverEvidence([EvidenceBlock(1, "ocr", "Two universities award this thesis. " * 5)], "ocr")
        answer = {"university": "test", "institution_status": "ambiguous"}
        cfg = {"universities": [{"id": "test", "template": "Test.upf"}]}
        with patch.object(watch, "extract_ocr", return_value=evidence), patch.object(watch, "_model_fields", return_value=answer):
            result, used = watch._rescue_university_from_ocr(Path("unused.pdf"), {}, cfg, fields)
        self.assertTrue(used)
        self.assertFalse(result["ok_to_stamp"])
        self.assertIn("university_ambiguous", result["risks"])
        self.assertEqual(assess({"decision": "reject"}, result, [], error_kind="rejection")["verdict"], "correct_rejection")

    def test_ocr_rescue_preserves_explicit_institution_conflict(self):
        fields = {"risks": ["university_not_on_cover", "university_conflicting_name"],
                  "university_id": "bergische-ihk", "author": "Wonseok Chae",
                  "year": "2026", "notes": []}
        self.assertFalse(watch._institution_unresolved(fields["risks"]))
        with patch.object(watch, "extract_ocr") as ocr, patch.object(watch, "_model_fields") as model:
            result, used = watch._rescue_university_from_ocr(Path("unused.pdf"), {}, {}, fields)
        self.assertFalse(used)
        self.assertFalse(result["ok_to_stamp"])
        ocr.assert_not_called()
        model.assert_not_called()

    def test_joint_awarding_is_vetoed_independently_of_model(self):
        self.assertTrue(watch.joint_award_on_cover("Gemeinsame Abschlussarbeit beider Hochschulen"))
        self.assertTrue(watch.joint_award_on_cover("Jointly awarded by both institutions"))
        self.assertFalse(watch.joint_award_on_cover("Gemeinsame Betreuung durch zwei Professoren"))
        self.assertFalse(watch.joint_award_on_cover("Joint thesis by two students"))

    def test_city_cannot_override_different_explicit_school(self):
        schools = [
            {"id": "college", "template": "Dortmund_Hochschule.upf", "aliases": ["Hochschule Dortmund"]},
            {"id": "university", "template": "TU_Dortmund.upf", "aliases": ["Technische Universität Dortmund"]},
        ]
        _, risks, _ = watch.resolve_university("Technische Universität Dortmund", "college", schools, None)
        self.assertIn("university_not_on_cover", risks)
        _, risks, _ = watch.resolve_university("Hochschule Dortmund", "college", schools, None)
        self.assertEqual(risks, [])

    def test_ambiguous_pick_is_blocked_even_when_present(self):
        cfg = {"universities": [{"id": "test", "name": "Test University", "aliases": ["Test University"]}]}
        answer = {"university": "test", "institution_status": "ambiguous", "author": "Nora Seidel", "year": "2026"}
        with patch.object(watch, "_model_fields", return_value=answer):
            fields = watch.extract_fields("Test University\nNora Seidel\n2026", {}, cfg)
        self.assertIn("university_ambiguous", fields["risks"])
        self.assertEqual(fields["university_id"], "")
        self.assertFalse(can_stamp(fields))
        self.assertFalse(watch._institution_unresolved(fields["risks"]))

    def test_birthplace_is_removed_only_with_combined_label(self):
        text = "Autorennamen, Geburtsort // Name, Place of Birth\nNora Seidel, Hagen\n2026"
        author, _ = watch.resolve_author(text, "Nora Seidel, Hagen", [])
        self.assertEqual(author, "Nora Seidel")
        author, _ = watch.resolve_author("Öztürk, Cem\n2026", "Öztürk, Cem", [])
        self.assertEqual(author, "Öztürk, Cem")

    def test_prompt_keeps_page_two_footer_and_image_positions(self):
        evidence = CoverEvidence([
            EvidenceBlock(1, "embedded_ocr", "First University", "upper image"),
            EvidenceBlock(1, "embedded_ocr", "Partner College", "lower image"),
            EvidenceBlock(1, "digital", "Nora Seidel\n2026"),
            EvidenceBlock(2, "digital", "Abstract " * 1500 + "\nAwarding University"),
        ], "digital+images")
        prompt = evidence.prompt()
        self.assertLessEqual(len(prompt), 2400)
        self.assertIn("upper image", prompt)
        self.assertIn("lower image", prompt)
        self.assertIn("page 2", prompt)
        self.assertIn("Awarding University", prompt)
        self.assertIn("Nora Seidel", prompt)


if __name__ == "__main__":
    unittest.main()
