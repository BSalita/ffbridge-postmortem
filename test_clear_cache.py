"""Visitors, the API and the chatbot tools share the page's cache folder: only a developer's own PC can clear it."""
import pathlib
import tempfile
import unittest
from unittest.mock import Mock, patch

import ffbridge_streamlit as page


class ClearCacheTests(unittest.TestCase):
    def files_left(self, environment):
        with tempfile.TemporaryDirectory() as folder:
            pathlib.Path(folder, 'df-1.parquet').write_bytes(b'x')
            with patch.dict(page.os.environ, {'STREAMLIT_ENV': environment}), patch.object(
                page, 'st', Mock(session_state=Mock(cache_dir=folder))
            ):
                page.clear_cache()
            return len(list(pathlib.Path(folder).iterdir()))

    def test_a_visitor_deletes_nothing(self):
        for environment in ('', 'production'):
            with self.subTest(environment=environment):
                self.assertEqual(self.files_left(environment), 1)

    def test_a_developer_clears_the_folder(self):
        self.assertEqual(self.files_left('development'), 0)


if __name__ == '__main__':
    unittest.main()
