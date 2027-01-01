"""Tes pengaman agent tanpa memanggil LLM sungguhan.

Jalankan: python test_agent.py
"""
import json
import time
import unittest

import agent


def scripted_llm(*replies):
    """LLM palsu yang membalas sesuai urutan, lalu mengulang balasan terakhir."""
    queue = list(replies)
    return lambda history: queue.pop(0) if len(queue) > 1 else queue[0]


def call(tool, **args):
    return json.dumps({"tool": tool, "args": args})


class SafetyTest(unittest.TestCase):
    def test_calculator_works(self):
        self.assertEqual(agent.calculator("sqrt(144) + 10"), "22.0")
        self.assertEqual(agent.calculator("-2 ** 3 + 7 % 4"), "-5")

    def test_calculator_rejects_code(self):
        for attack in ["().__class__.__base__.__subclasses__()", "__import__('os').system('ls')",
                       "[x for x in (1,2)]", "'a' * 9", "9 ** 9 ** 9"]:
            with self.assertRaises(ValueError, msg=attack):
                agent.calculator(attack)

    def test_files_outside_workspace_are_blocked(self):
        for path in ["../../README.md", "/etc/passwd", "~/../../etc/passwd"]:
            result = agent.run_tool("read_file", {"path": path}, timeout=3)
            self.assertIn("Error", result, msg=path)

    def test_hidden_files_are_blocked(self):
        self.assertIn("PermissionError", agent.run_tool("read_file", {"path": ".env"}, timeout=3))

    def test_unknown_tool_is_blocked(self):
        self.assertIn("whitelist", agent.run_tool("delete_file", {"path": "agent.py"}, timeout=3))

    def test_slow_tool_is_abandoned(self):
        agent.TOOLS["lambat"] = (lambda: time.sleep(5), {})
        self.addCleanup(agent.TOOLS.pop, "lambat")
        start = time.time()
        self.assertIn("batas", agent.run_tool("lambat", {}, timeout=0.2))
        self.assertLess(time.time() - start, 1)

    def test_repeated_action_stops_agent(self):
        answer = agent.run_agent(scripted_llm(call("list_dir", path=".")), "x", verbose=False)
        self.assertIn("mengulang", answer)

    def test_normal_task(self):
        llm = scripted_llm(call("calculator", expr="6 * 7") + "\nteks tambahan", '{"final_answer": "42"}')
        self.assertEqual(agent.run_agent(llm, "6 x 7?", verbose=False), "42")


if __name__ == "__main__":
    unittest.main()
