"""Training admission regressions; all approvals below are isolated test fixtures."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import training_data as d


class AdmissionTests(unittest.TestCase):
    def setUp(self):
        root = d.HERE / "runtime"
        self.temporary = tempfile.TemporaryDirectory(dir=root)
        self.root = Path(self.temporary.name)
        self.patch = patch.multiple(d, HERE=self.root,CURATED=self.root/"curated",AUGMENTED=self.root/"aug",NEGATIVE=self.root/"neg")
        self.patch.start()
        for folder in [d.CURATED,d.AUGMENTED,d.NEGATIVE,self.root/"runtime"]:
            folder.mkdir(parents=True,exist_ok=True)
        self.rows,self.lineage,self.negative,self.decisions = [],[],[],{}
        for i,label in enumerate(["小诺小诺","康伴康伴","non_wake"]):
            parent = f"fixture_parent_{i}"
            item_id = f"fixture_sample_{i}"
            directory = d.AUGMENTED if i < 2 else d.NEGATIVE
            wave = directory / (item_id+".wav")
            wave.write_bytes(f"test fixture, not actual speech {i}".encode())
            sha = d.digest(wave)
            text = label if i < 2 else "今天天气怎么样"
            row = {"id":item_id,"parent_id":parent,"path":str(wave),"sha256":sha,"label":label,"transcript":text,
                   "split":"train","split_group":f"fixture_group_{i}","sampling_weight":1/3}
            self.rows.append(row)
            self.decisions[parent] = {"status":"approved","sha256":sha,"explicit_listening_confirmation":True,"reviewer":"local_user"}
            if i < 2:
                self.lineage.append({"id":item_id,"parent_id":parent,"sha256_16k":sha,"parent_sha256":sha,
                     "text":text,"wav16k":wave.name,"scene":"original","snr_target_db":None})
            else:
                self.negative.append({"id":item_id,"sha256_16k":sha,"wav16k":wave.name,"text":text,"negative_type":"ordinary_speech"})
        self.persist()

    def persist(self):
        for path,rows in [(d.CURATED/"baseline_clean.jsonl",self.rows),(d.AUGMENTED/"manifest.jsonl",self.lineage),(d.NEGATIVE/"manifest.jsonl",self.negative)]:
            path.write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in rows),encoding="utf-8")
        (d.CURATED/"synthetic_dev.jsonl").write_text(json.dumps({"split_group":"held_out_fixture_group"})+"\n",encoding="utf-8")
        (self.root/"runtime/human-review.json").write_text(json.dumps({"decisions":self.decisions}),encoding="utf-8")

    def tearDown(self):
        self.patch.stop()
        # The absolute temporary target is created and verified inside task runtime.
        self.assertTrue(self.root.resolve().is_relative_to((d.HERE/"runtime").resolve()))
        self.temporary.cleanup()

    def test_valid_reviewed_fixture(self):
        self.assertEqual(len(d.load_reviewed_stage("baseline_clean")),3)

    def test_explicit_confirmation_required(self):
        self.decisions[self.rows[0]["parent_id"]]["explicit_listening_confirmation"] = False
        self.persist()
        with self.assertRaisesRegex(d.DataNotReady,"explicit human approval"):
            d.load_reviewed_stage("baseline_clean")

    def test_recorded_chat_bulk_approval_is_accepted(self):
        for decision in self.decisions.values():
            decision.update(explicit_listening_confirmation=False,explicit_bulk_approval=True,approval_method="user_chat_bulk",source_message="都通过了，别让我一个个点")
        self.persist()
        self.assertEqual(len(d.load_reviewed_stage("baseline_clean")),3)

    def test_bulk_flag_without_user_message_is_rejected(self):
        decision = self.decisions[self.rows[0]["parent_id"]]
        decision.update(explicit_listening_confirmation=False,explicit_bulk_approval=True,approval_method="user_chat_bulk")
        self.persist()
        with self.assertRaisesRegex(d.DataNotReady,"explicit human approval"):
            d.load_reviewed_stage("baseline_clean")

    def test_audio_mutation_rejected(self):
        Path(self.rows[0]["path"]).write_bytes(b"changed after review")
        with self.assertRaisesRegex(d.DataNotReady,"waveform changed"):
            d.load_reviewed_stage("baseline_clean")

    def test_wrong_snr_stage_rejected(self):
        self.lineage[0].update(scene="crowd",snr_target_db=12)
        self.persist()
        with self.assertRaisesRegex(d.DataNotReady,"outside the requested curriculum"):
            d.load_reviewed_stage("baseline_clean")

    def test_label_tampering_rejected(self):
        self.rows[0]["transcript"] = "different words"
        self.persist()
        with self.assertRaisesRegex(d.DataNotReady,"Transcript differs"):
            d.load_reviewed_stage("baseline_clean")

    def test_source_group_leakage_rejected(self):
        (d.CURATED/"synthetic_dev.jsonl").write_text(json.dumps({"split_group":self.rows[0]["split_group"]})+"\n",encoding="utf-8")
        with self.assertRaisesRegex(d.DataNotReady,"source-group leakage"):
            d.load_reviewed_stage("baseline_clean")


if __name__ == "__main__":
    unittest.main()
