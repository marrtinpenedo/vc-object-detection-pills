import unittest

from scripts.results_index import build


class ResultsIndexTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.index = build()

    def test_training_lineage_and_shared_validation(self):
        trainings = self.index["trainings"]
        evaluations = self.index["evaluations"]
        self.assertEqual((len(trainings), len(evaluations)), (84, 95))
        for evaluation in evaluations.values():
            if evaluation["detector"] == "ensemble":
                continue
            linked, = evaluation["training_ids"]
            self.assertEqual(trainings[linked]["checkpoint_sha256"][evaluation["checkpoint_kind"]],
                             evaluation["checkpoint_sha256"])
        cross_phase = [e for e in evaluations.values() if e["experiment"] == "exp-007"
                       and e["phase"] == "c" and trainings[e["training_ids"][0]]["phase"] in {"a", "b"}]
        self.assertEqual(len(cross_phase), 8)
        controls = self.index["reused_controls"]
        for phase, count in (("b", 4), ("c", 6), ("d", 1)):
            inputs = controls[f"exp-009/{phase}"]["inputs"]
            self.assertEqual(len(inputs), count)
            for item in inputs:
                self.assertEqual(item["training_ids"], evaluations[item["evaluation_id"]]["training_ids"])

    def test_ensemble_and_joint_test_are_distinct(self):
        evaluations = self.index["evaluations"]
        ensemble, = (e for e in evaluations.values() if e["detector"] == "ensemble")
        self.assertIsNone(ensemble["checkpoint_sha256"])
        for backend, key in ensemble["input_evaluation_ids"].items():
            model = evaluations[key]
            self.assertEqual((model["detector"], model["experiment"], model["variant"]), (backend, "exp-002", "control"))
        groups = self.index["joint_evaluations"]
        self.assertEqual(len(groups), 12)
        joint, = (g for g in groups.values() if g["split"] == "test")
        self.assertEqual({evaluations[key]["detector"] for key in joint["evaluations"]}, {"yolo", "cascade"})
        self.assertEqual({self.index["trainings"][key]["phase"] for key in joint["trainings"]}, {"c", "d"})

    def test_index_publishes_repository_locations(self):
        for kind in ("trainings", "evaluations"):
            for row in self.index[kind].values():
                self.assertTrue(row["source"]["path"].startswith("experiments/"))
                self.assertNotIn("..", row["source"]["path"].split("/"))
                self.assertIsNone(row.get("job_id"))
                self.assertIsNone(row.get("host"))
