"""API tests.   python -m unittest discover -s tests"""
import io
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app import app  # noqa: E402


class ApiTests(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()

    def upload_example(self, example="blobs_outliers"):
        return self.client.post("/api/upload", json={"example": example}).get_json()

    def detect(self, dataset, **overrides):
        payload = {"dataset_id": dataset["dataset_id"], "features": dataset["columns"],
                   "contamination": 0.05, "n_estimators": 100, **overrides}
        return self.client.post("/api/detect", json=payload)

    def test_examples_listed(self):
        ids = {e["id"] for e in self.client.get("/api/examples").get_json()}
        self.assertEqual(ids, {"blobs_outliers", "transactions", "sensor_readings"})

    def test_upload_csv_file_skips_text_columns(self):
        csv = b"a,b,label\n1,2,x\n3,4,y\n5,6,z\n"
        body = self.client.post("/api/upload", data={"file": (io.BytesIO(csv), "t.csv")}).get_json()
        self.assertEqual(body["columns"], ["a", "b"])
        self.assertEqual(body["skipped"], ["label"])

    def test_rejects_bad_uploads(self):
        for csv in (b"only\n1\n2\n", b"", b"a,b\n"):
            res = self.client.post("/api/upload", data={"file": (io.BytesIO(csv), "t.csv")})
            self.assertEqual(res.status_code, 400, csv)

    def test_detection_flags_requested_fraction(self):
        result = self.detect(self.upload_example(), contamination=0.04).get_json()
        self.assertEqual(result["n_rows"], 500)
        self.assertEqual(len(result["scores"]), 500)
        self.assertAlmostEqual(result["n_anomalies"] / 500, 0.04, delta=0.01)
        flagged = [s for s, l in zip(result["scores"], result["labels"]) if l]
        self.assertGreater(min(flagged), result["threshold"] - 1e-3)

    def test_contamination_only_moves_the_threshold(self):
        dataset = self.upload_example()
        low = self.detect(dataset, contamination=0.02).get_json()
        high = self.detect(dataset, contamination=0.20).get_json()
        self.assertEqual(low["scores"], high["scores"])  # same seed + same trees
        self.assertLess(low["n_anomalies"], high["n_anomalies"])
        self.assertGreater(low["threshold"], high["threshold"])

    def test_missing_values_are_imputed_and_reported(self):
        result = self.detect(self.upload_example("sensor_readings")).get_json()
        self.assertEqual(result["n_imputed_rows"], 8)
        self.assertEqual(result["n_rows"], 800)

    def test_top_anomalies_are_explained(self):
        top = self.detect(self.upload_example()).get_json()["top"]
        self.assertEqual(len(top), 10)
        self.assertEqual(top[0]["score"], max(t["score"] for t in top))
        self.assertIn(top[0]["feature"], ("x", "y"))

    def test_parameter_validation(self):
        dataset = self.upload_example()
        bad = [dict(contamination=0), dict(contamination=0.9), dict(contamination="high"),
               dict(n_estimators=0), dict(n_estimators=5000), dict(n_estimators=2.5),
               dict(features=[]), dict(features=["nope"])]
        for overrides in bad:
            self.assertEqual(self.detect(dataset, **overrides).status_code, 400, overrides)
        self.assertEqual(self.detect(dataset, contamination="auto").status_code, 200)

    def test_unknown_dataset_returns_410(self):
        res = self.client.post("/api/detect", json={"dataset_id": "gone", "features": ["x"],
                                                    "contamination": 0.1, "n_estimators": 10})
        self.assertEqual(res.status_code, 410)

    def test_index_served(self):
        page = self.client.get("/")
        self.assertEqual(page.status_code, 200)
        page.close()
        self.assertEqual(self.client.get("/healthz").get_json(), {"status": "ok"})


if __name__ == "__main__":
    unittest.main()
