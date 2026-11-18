import copy
import importlib.util
import json
from pathlib import Path
import re
import unittest


ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = (
    ROOT / 'scripts' / 'dataset_compression'
    / 'frame2kg_yc2-ct_dataset_conversion' / 'release_compact_tokens'
    / 'graph_tokens.py'
)
spec = importlib.util.spec_from_file_location('original_graph_tokens', MODULE_PATH)
graph_tokens = importlib.util.module_from_spec(spec)
spec.loader.exec_module(graph_tokens)


class OriginalGraphTokensTests(unittest.TestCase):
    def setUp(self):
        self.graph = json.loads((ROOT / 'examples' / 'graph.json').read_text())

    def test_existing_ct_example_matches_original_serializer(self):
        expected = (ROOT / 'examples' / 'graph.ct').read_text().strip()
        self.assertEqual(graph_tokens.graph_to_token_string(self.graph), expected)

    def test_parser_preserves_example_content_in_its_normalized_schema(self):
        parsed = graph_tokens.parse_token_string((ROOT / 'examples' / 'graph.ct').read_text())
        self.assertEqual(parsed, {
            'nodes': [
                {'id': 'bowl1', 'label': 'mixing bowl', 'bbox': '0.08 0.39 0.94 0.82',
                 'conf': '0.85', 'attributes': {'appearance': 'white ceramic', 'size': 'large'}},
                {'id': 'countertop1', 'label': 'countertop', 'bbox': '0.0 0.35 1.0 1.0',
                 'conf': '0.9', 'attributes': {}},
            ],
            'edges': [{'source': 'bowl1', 'predicate': 'on', 'target': 'countertop1'}],
        })

    def test_emitted_vocabulary_has_fourteen_markers(self):
        stream = graph_tokens.graph_to_token_string(self.graph)
        markers = set(re.findall(r'<\|[^|]+\|>', stream))
        self.assertEqual(markers, {
            '<|graph|>', '<|nodes|>', '<|node|>', '<|id|>', '<|label|>', '<|bbox|>',
            '<|conf|>', '<|attrs|>', '<|edges|>', '<|edge|>', '<|src|>', '<|pred|>',
            '<|tgt|>', '<|end_graph|>',
        })

    def test_empty_graph_round_trip(self):
        empty = {'nodes': [], 'edges': []}
        stream = graph_tokens.graph_to_token_string(empty)
        self.assertEqual(stream, '<|graph|><|nodes|><|edges|><|end_graph|>')
        self.assertEqual(graph_tokens.parse_token_string(stream), empty)

    def test_literal_markers_in_values_are_rejected(self):
        for marker in ['<|label|>', '<|end_node|>', '<|end_edge|>']:
            with self.subTest(marker=marker):
                self.graph['nodes'][0]['label'] = 'literal ' + marker
                with self.assertRaises(ValueError):
                    graph_tokens.graph_to_token_string(self.graph)

    def test_attribute_value_can_contain_equals(self):
        self.graph['nodes'][0]['attributes'] = {'appearance': 'a=b'}
        parsed = graph_tokens.parse_token_string(graph_tokens.graph_to_token_string(self.graph))
        self.assertEqual(parsed['nodes'][0]['attributes'], {'appearance': 'a=b'})

    def test_attribute_key_cannot_contain_equals(self):
        self.graph['nodes'][0]['attributes'] = {'a=b': 'value'}
        with self.assertRaises(ValueError):
            graph_tokens.graph_to_token_string(self.graph)

    def test_original_normalization_drops_null_and_empty_attribute_values(self):
        self.graph['nodes'][0]['attributes'] = {'null': None, 'empty': ' ', 'kept': 'white\nceramic'}
        parsed = graph_tokens.parse_token_string(graph_tokens.graph_to_token_string(self.graph))
        self.assertEqual(parsed['nodes'][0]['attributes'], {'kept': 'white ceramic'})

    def test_location_requires_five_fields(self):
        self.graph['nodes'][0]['location'] = '0.1,0.2,0.3,0.4'
        self.assertIn('invalid_location', {issue['reason'] for issue in graph_tokens.invalid_graph_issues(self.graph)})
        with self.assertRaises(ValueError):
            graph_tokens.graph_to_token_string(self.graph)

    def test_duplicate_node_id_is_reported(self):
        self.graph['nodes'].append(copy.deepcopy(self.graph['nodes'][0]))
        self.assertIn('duplicate_node_id', {issue['reason'] for issue in graph_tokens.invalid_graph_issues(self.graph)})

    def test_dangling_edge_target_is_reported(self):
        self.graph['edges'][0]['target'] = 'absent'
        self.assertIn('unknown_edge_target', {issue['reason'] for issue in graph_tokens.invalid_graph_issues(self.graph)})

    def test_trailing_non_whitespace_content_is_rejected(self):
        stream = graph_tokens.graph_to_token_string(self.graph)
        with self.assertRaises(AssertionError):
            graph_tokens.parse_token_string(stream + 'unexpected')


if __name__ == '__main__':
    unittest.main()
