import json
import os
import unittest
import sys
from datetime import datetime, timedelta
from unittest.mock import MagicMock

# Comprehensive Mock for running tests in lightweight environments
MOCK_MODULES = [
    'torch', 'torch.nn.functional', 'torchvision', 'torchvision.transforms.functional',
    'torchcodec', 'torchcodec.decoders', 'ultralytics', 'numpy'
]
for mod in MOCK_MODULES:
    sys.modules[mod] = MagicMock()

from compact_videos_reid import load_motion_intervals

class TestMotionLogic(unittest.TestCase):
    def setUp(self):
        self.test_log_dir = "test_logs"
        os.makedirs(self.test_log_dir, exist_ok=True)
        self.cam_name = "TestCam"
        self.base_ts = datetime.fromisoformat("2026-03-20T10:00:00").astimezone()
        self.duration = 3600 # 1 hour
    
    def tearDown(self):
        import shutil
        if os.path.exists(self.test_log_dir):
            shutil.rmtree(self.test_log_dir)

    def write_log(self, events):
        log_path = os.path.join(self.test_log_dir, f"{self.cam_name}-2026-03-20_10-00.jsonl")
        with open(log_path, "w") as f:
            for ev in events:
                f.write(json.dumps(ev) + "\n")
        return log_path

    def test_basic_motion(self):
        # 10:05 to 10:06
        ts1 = self.base_ts + timedelta(minutes=5)
        ts2 = self.base_ts + timedelta(minutes=6)
        
        events = [
            {
                "ts": ts1.isoformat(),
                "event": "motion_detected",
                "topic": "tns1:RuleEngine/FieldDetector/ObjectsInside",
                "src_Rule": "HumanDetector",
                "data_IsInside": "true",
                "ObjectId": "1"
            },
            {
                "ts": ts2.isoformat(),
                "event": "motion_detected",
                "topic": "tns1:RuleEngine/FieldDetector/ObjectsInside",
                "src_Rule": "HumanDetector",
                "data_IsInside": "false",
                "ObjectId": "1"
            }
        ]
        self.write_log(events)
        intervals = load_motion_intervals(self.test_log_dir, self.cam_name, self.base_ts, self.duration)
        
        # 5 mins = 300s, 6 mins = 360s
        self.assertEqual(len(intervals), 1)
        self.assertEqual(intervals[0], (300.0, 360.0))

    def test_objectId_differentiation(self):
        # Two objects, one stays longer
        ts1 = self.base_ts + timedelta(minutes=1)
        ts2 = self.base_ts + timedelta(minutes=2)
        ts3 = self.base_ts + timedelta(minutes=3)
        ts4 = self.base_ts + timedelta(minutes=4)
        
        events = [
            {"ts": ts1.isoformat(), "event": "motion_detected", "data_IsInside": "true", "ObjectId": "1", "topic": "t"},
            {"ts": ts2.isoformat(), "event": "motion_detected", "data_IsInside": "true", "ObjectId": "2", "topic": "t"},
            {"ts": ts3.isoformat(), "event": "motion_detected", "data_IsInside": "false", "ObjectId": "1", "topic": "t"},
            {"ts": ts4.isoformat(), "event": "motion_detected", "data_IsInside": "false", "ObjectId": "2", "topic": "t"},
        ]
        self.write_log(events)
        intervals = load_motion_intervals(self.test_log_dir, self.cam_name, self.base_ts, self.duration)
        
        # They overlap, so they should be merged into one span: 60s to 240s
        self.assertEqual(len(intervals), 1)
        self.assertEqual(intervals[0], (60.0, 240.0))

if __name__ == "__main__":
    unittest.main()
