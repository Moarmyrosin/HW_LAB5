import tempfile
import unittest
from pathlib import Path

from lab5.data import LABELS, Post, data_directory, load_posts, make_groups, make_split, read_text


class DataTests(unittest.TestCase):
    def test_single_and_nested_extraction(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "project5"
            nested = root / "project5"
            with self.assertRaisesRegex(FileNotFoundError, "--data"):
                data_directory(root)
            for folder in (nested, root):
                (folder / "data").mkdir(parents=True)
                for name in ("train.txt", "test_without_label.txt"):
                    (folder / name).touch()
                self.assertEqual(data_directory(root), folder)

    def test_decoding_and_cleanup(self):
        raw = "“@Nick \n #Joy &amp; sunshine https://t.co/test".encode("gb18030")
        self.assertEqual(read_text(raw), ("“@user #Joy & sunshine http", "gb18030"))
        self.assertEqual(read_text("happy ☀".encode()), ("happy ☀", "utf8"))

    def test_manifest_order_and_overlap(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "data").mkdir()
            for key in ("1", "2", "3"):
                (root / "data" / f"{key}.txt").write_bytes(b"hi")
                (root / "data" / f"{key}.jpg").write_bytes(key.encode())
            (root / "train.txt").write_text("guid,tag\n1,neutral\n")
            test = root / "test_without_label.txt"
            test.write_text("guid,tag\n3,null\n2,null\n")
            self.assertEqual([p.guid for p in load_posts(root)[1]], ["3", "2"])
            test.write_text("guid,tag\n1,null\n")
            with self.assertRaises(ValueError):
                load_posts(root)
            test.write_text("guid,tag\n2,neutral\n")
            with self.assertRaises(ValueError):
                load_posts(root)

    def test_transitive_duplicates(self):
        posts = [Post(str(i), LABELS[i % 3], str(i), Path(), str(i), "utf8")
                 for i in range(60)]
        posts[1] = Post("1", "neutral", "0", Path(), "2", "utf8")
        self.assertEqual(len(set(make_groups(posts)[:3])), 1)
        _, groups, train, valid = make_split(posts)
        self.assertFalse(set(groups[train]) & set(groups[valid]))
        self.assertEqual(len(train) + len(valid), len(posts))
        self.assertEqual(list(valid), list(make_split(posts)[3]))
