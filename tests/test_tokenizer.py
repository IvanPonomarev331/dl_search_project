"""Regression cases for Unix syntax that the homework word splitter discarded."""

import unittest

from src.retrieval.tokenizer import normalize_text, tokenize


class TokenizerTests(unittest.TestCase):
    def test_normalization_and_negations(self):
        self.assertEqual(normalize_text("cafe\u0301 &amp; can’t"), "café & can't")
        self.assertEqual(tokenize("DO NOT remove files without asking"),
                         ["do", "not", "remove", "files", "without", "asking"])

    def test_unix_names_keep_case_and_boundaries(self):
        self.assertEqual(
            tokenize("grep -F -f --ignore-case /etc/Passwd ~/.ssh/config Foo.log .bashrc"),
            ["grep", "-F", "-f", "--ignore-case", "/etc/Passwd", "~/.ssh/config",
             "Foo.log", ".bashrc"],
        )

    def test_variables_operators_and_ordinary_words(self):
        self.assertEqual(
            tokenize("${HOME} $HOME $home $? 2>&amp;1 | grep &gt;&gt; out.log"),
            ["$HOME", "$HOME", "$home", "$?", "2>&1", "|", "grep", ">>", "out.log"],
        )
        self.assertEqual(tokenize("APT-GET C++ files failing"),
                         ["apt-get", "c++", "files", "failing"])

    def test_relative_paths_preserve_structure_and_case(self):
        self.assertEqual(tokenize("Foo/Bar foo/bar Foo Bar"),
                         ["Foo/Bar", "foo/bar", "foo", "bar"])
        self.assertEqual(tokenize("src/main.py ./Foo/Bar ../Foo/Bar"),
                         ["src/main.py", "./Foo/Bar", "../Foo/Bar"])

    def test_markdown_and_punctuation_do_not_join_words(self):
        self.assertEqual(tokenize("`/usr/local`, --help. hello,world /"),
                         ["/usr/local", "--help", "hello", "world", "/"])
        self.assertEqual(tokenize("\n !!! \t"), [])


if __name__ == "__main__":
    unittest.main()
