import tempfile
import unittest
from pathlib import Path
from xml.etree import ElementTree

from src.evaluation.ivf_plot import write_ivf_plot


class IVFPlotTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.directory = Path(tmp.name)
        self.csv = self.directory / "benchmark.csv"
        self.svg = self.directory / "tradeoffs.svg"
        self.header = "backend,nlist,nprobe,scan_fraction,recall@100,median_ms,rerank_ndcg@10\n"

    def test_curves_follow_nprobe_and_output_is_repeatable(self):
        self.csv.write_text(self.header + "exact,0,0,1,1,3.2,0.37\n"
                            "ivf,64,2,0.05,0.6,0.35,0.36\n"
                            "ivf,64,1,0.01,0.3,0.45,0.34\n"
                            "ivf,128,1,0.005,0.2,0.2,0.35\n")
        write_ivf_plot(self.directory)
        first = self.svg.read_bytes()
        doc = ElementTree.fromstring(first)
        self.assertEqual(len(doc.findall("{*}polyline")), 4)
        self.assertEqual(len(doc.findall("{*}circle/{*}title")), 6)
        self.assertIn("nlist=64, nprobe=1", doc.find("{*}circle/{*}title").text)
        self.assertIn("Точный поиск", "".join(doc.itertext()))
        write_ivf_plot(self.directory)
        self.assertEqual(self.svg.read_bytes(), first)

    def test_single_latency_empty_scan_and_constant_quality(self):
        self.csv.write_text(self.header + "exact,0,0,1,1,0.1,1\nivf,2,1,0,0,0.1,1\n")
        write_ivf_plot(self.directory)
        doc = ElementTree.parse(self.svg)
        self.assertEqual(len(doc.findall("{*}polyline")), 2)
        self.assertIn("nDCG@10 после MiniLM", "".join(doc.getroot().itertext()))

    def test_requires_exact_reference(self):
        self.csv.write_text(self.header + "ivf,64,1,0.01,0.3,0.45,0.34\n")
        with self.assertRaisesRegex(ValueError, "exact"):
            write_ivf_plot(self.directory)
