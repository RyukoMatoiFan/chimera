import json
import queue
import sys
from unittest.mock import Mock, patch

from chimera.gui import ToolkitGUI, run_worker


def test_save_config(tmp_path):
    path = tmp_path / "settings.json"
    values = ["ties", "", "auto", "", " x, y ", " z , ", "", "", False, False]
    variables = [Mock(get=Mock(return_value=value)) for value in values]
    with patch("chimera.gui.filedialog.asksaveasfilename", return_value=str(path)):
        ToolkitGUI._save_config(None, *variables)
    data = json.loads(path.read_text())
    assert data["density"] == "auto" and "weights" not in data
    assert data["include"] == ["x", "y"] and data["exclude"] == ["z"]


def test_worker():
    events = queue.Queue()
    run_worker([sys.executable, "-c", "print('hello'); raise SystemExit(3)"], events)
    assert events.get_nowait()[0] == "started"
    assert events.get_nowait() == ("line", "hello")
    assert events.get_nowait() == ("done", 3)


def test_cancel_before_start():
    gui = Mock(cancelled=True, events=queue.Queue(), run_buttons=[Mock()])
    gui._cancel.side_effect = lambda: ToolkitGUI._cancel(gui)
    process = Mock()
    process.poll.return_value = None
    gui.events.put(("started", process))
    gui.events.put(("done", 1))
    ToolkitGUI._poll(gui)
    process.kill.assert_called_once()
    gui.run_buttons[0].configure.assert_called_with(state="normal")
    assert not gui.busy
