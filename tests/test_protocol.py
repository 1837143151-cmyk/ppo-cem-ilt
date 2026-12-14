import unittest
from ilt.protocol import compare
from ilt.runtime import read


class Protocol(unittest.TestCase):
    def test_reference(self):
        for record in read("paper.json")["layouts"]:
            compare(record, record)

    def test_invalid_counts(self):
        row = read("paper.json")["layouts"][0].copy()
        row["total_calls"] -= 1
        with self.assertRaisesRegex(ValueError, "accounting"):
            compare(row, row)

    def test_cap_violation(self):
        row = read("paper.json")["layouts"][0]
        row["cem"]["pvband"] = row["ppo"]["pvband"] * 1.026
        with self.assertRaisesRegex(ValueError, "cap"):
            compare(row, row)

    def test_wrong_hash(self):
        row = read("paper.json")["layouts"][0]
        with self.assertRaisesRegex(ValueError, "sha256"):
            compare(dict(row, ppo_sha256="wrong"), row)
