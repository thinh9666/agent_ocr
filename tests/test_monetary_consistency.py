from decimal import Decimal
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from src.monetary.consistency import analyze_consistency, parse_amount


def receipt(*pairs):
    return {
        "sample_id": 1,
        "regions": [{"region_id": i, "text": text} for i, (_, text) in enumerate(pairs)],
        "closedset": {"nodes": [
            {"region_id": i, "label_id": label} for i, (label, _) in enumerate(pairs)
        ]},
    }


class MonetaryConsistencyTests(unittest.TestCase):
    def test_subtotal_only(self):
        result = analyze_consistency(receipt((15, "0.10"), (15, "0.20"), (17, "0.30"), (23, "0.30")))
        self.assertEqual(result["status"], "success")
        self.assertEqual(result["category"], "subtotal")

    def test_subtotal_with_tax_and_tip(self):
        result = analyze_consistency(receipt((15, "RM1,000.00"), (17, "1000"), (19, "10"), (21, "1"), (23, "1011")))
        self.assertEqual(result["status"], "success")

    def test_both_checks_required(self):
        for subtotal, total in [("10", "11"), ("11", "11")]:
            result = analyze_consistency(receipt((15, "10"), (17, subtotal), (23, total)))
            self.assertEqual(result["status"], "failure")

    def test_no_subtotal_adds_tax_and_tip(self):
        for charges, total in [
            ([], "10"),
            ([(19, "2")], "12"),
            ([(21, "1")], "11"),
            ([(19, "2"), (21, "1")], "13"),
        ]:
            result = analyze_consistency(receipt((15, "10"), *charges, (23, total)))
            self.assertEqual(result["status"], "success")
            self.assertEqual(result["expected_item_sum"], "10")
            self.assertEqual(result["expected_total"], total)
            self.assertEqual(result["item_difference"], "0")
            self.assertEqual(result["total_difference"], "0")
        result = analyze_consistency(receipt((15, "10"), (19, "2"), (21, "1"), (23, "10")))
        self.assertEqual(result["status"], "failure")
        self.assertEqual(result["item_difference"], "-3")
        self.assertEqual(result["total_difference"], "-3")

    def test_missing_and_invalid_fields(self):
        for rows in [
            [(23, "0")],
            [(15, "1")],
            [(15, "1O"), (23, "10")],
            [(15, "10"), (17, "???"), (23, "10")],
            [(15, "10"), (23, "10"), (23, "11")],
            [(15, "10"), (17, "10"), (19, "???"), (23, "10")],
            [(15, "10"), (19, "???"), (23, "10")],
            [(15, "10"), (21, "???"), (23, "10")],
        ]:
            self.assertEqual(analyze_consistency(receipt(*rows))["status"], "failure")

    def test_amount_ignores_currency_and_tax_suffix(self):
        for text, expected in [
            ("$12.97 J", "12.97"), ("€ 12.97", "12.97"),
            ("RM1,000.00", "1000.00"), ("12.97USD", "12.97"),
            ("5.00J", "5.00"), ("8,50", "8.50"), ("€43,80", "43.80"),
            (".50", "0.50"), ("$.70", "0.70"), (",50", "0.50"),
            ("1.050,00", "1050.00"), ("1,050.00", "1050.00"), ("1,050", "1050"),
            ("1.12-T", "1.12"), (".88 T", "0.88"), ("4.99 T F", "4.99"),
            ("2,49 B", "2.49"), ("-€1.234,56", "-1234.56"), ("-$4.00", "-4.00"),
            ("$-4.00 J", "-4.00"), ("12.97 ₫", "12.97"),
        ]:
            with self.subTest(text=text):
                self.assertEqual(parse_amount(text), Decimal(expected))
        for text in ["1O", "1,000O", "???", "$12.97 5.00", "12.3.4", "5%", "12,3,4", "12.34,56", "0.05 0", "18%=2.88", "2.40 T1", "-$-4.00"]:
            with self.subTest(text=text):
                with self.assertRaises(ValueError):
                    parse_amount(text)

    def test_duplicate_totals_same_amount(self):
        result = analyze_consistency(receipt(
            (15, "$12.97 J"), (15, "$5.00 J"), (17, "$17.97"),
            (19, "$1.00"), (23, "$18.97"), (23, "18.970 USD"),
        ))
        self.assertEqual(result["status"], "success")
        self.assertEqual(result["total"], "18.97")
        self.assertEqual(result["warnings"], ["duplicate_totals_same_amount"])
        self.assertEqual(len(result["fields"]["23"]), 2)

    def test_duplicate_subtotals_same_amount(self):
        result = analyze_consistency(receipt(
            (15, "12,33"), (17, "12.33"), (17, "€12,33"),
            (19, ".28"), (23, "12.61"),
        ))
        self.assertEqual(result["status"], "success")
        self.assertEqual(result["subtotal"], "12.33")
        self.assertEqual(result["warnings"], ["duplicate_subtotals_same_amount"])
        self.assertEqual(len(result["fields"]["17"]), 2)

    def test_duplicate_subtotals_different_or_invalid(self):
        for second in ["12.34", "???"]:
            with self.subTest(second=second):
                result = analyze_consistency(receipt(
                    (15, "12.33"), (17, "12.33"), (17, second), (23, "12.33"),
                ))
                self.assertEqual(result["status"], "failure")
                self.assertIsNone(result["subtotal"])
                self.assertIn("multiple_subtotals", result["errors"])

    def test_cli_four_groups_and_rerun(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inputs, spatial, output = (root / name for name in ("kie", "spatial", "output"))
            samples = [
                ([(15, "1"), (17, "1"), (23, "1")], "success", "subtotal"),
                ([(15, "1"), (19, "0.5"), (21, "0.5"), (23, "2")], "success", "no_subtotal"),
                ([(15, "1"), (17, "2"), (23, "2")], "failure", "subtotal"),
                ([(15, "1"), (23, "2")], "failure", "no_subtotal"),
            ]
            for i, (rows, _, _) in enumerate(samples, 1):
                folder = inputs / str(i)
                folder.mkdir(parents=True)
                obj = receipt(*rows)
                obj["sample_id"] = i
                (folder / "result.json").write_text(json.dumps(obj))
                image = spatial / str(i) / "visualize_full.png"
                image.parent.mkdir(parents=True)
                image.write_bytes(b"mock-image")
            command = [sys.executable, "scripts/monetary/run_consistency.py",
                       "--kie-unwarp-root", str(inputs), "--spatial-root", str(spatial),
                       "--output-root", str(output)]
            subprocess.run(command, check=True, capture_output=True)
            for i, (_, status, category) in enumerate(samples, 1):
                folder = output / status / category / str(i)
                self.assertEqual((folder / "visualize_full.png").read_bytes(), b"mock-image")
                self.assertTrue((folder / "result.json").is_file())
                self.assertTrue((folder / "consistency.json").is_file())
            obj = receipt((15, "2"), (23, "2"))
            obj["sample_id"] = 4
            (inputs / "4" / "result.json").write_text(json.dumps(obj))
            subprocess.run(command + ["--sample-id", "4"], check=True, capture_output=True)
            self.assertFalse((output / "failure/no_subtotal/4").exists())
            self.assertTrue((output / "success/no_subtotal/4/consistency.json").exists())


if __name__ == "__main__":
    unittest.main()
