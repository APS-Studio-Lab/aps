"""Keep synthetic work separate from production dispatch and credentials."""

import unittest
from pathlib import Path

import yaml


class RehearsalTests(unittest.TestCase):
    def setUp(self):
        workflow = Path(".github/workflows/post_production.yml")
        self.config = yaml.load(workflow.read_text(), Loader=yaml.BaseLoader)
        self.jobs = self.config["jobs"]

    def test_no_production_secrets(self):
        self.assertNotIn("env", self.config)
        self.assertNotIn("secrets.", str(self.jobs["rehearsal"]))
        self.assertEqual(self.jobs["rehearsal"]["permissions"], {"contents": "read"})
        self.assertEqual(set(self.config["on"]), {"workflow_dispatch"})

    def test_dispatch_guards(self):
        self.assertEqual(
            self.jobs["rehearsal"]["if"],
            "github.ref == 'refs/heads/season-2/verified-delivery' && inputs.job == 'synthetic-rehearsal'",
        )
        self.assertEqual(
            self.jobs["render"]["if"],
            "github.ref == 'refs/heads/main' && inputs.job != 'synthetic-rehearsal'",
        )
