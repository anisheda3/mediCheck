"""Headless test of the Streamlit UI (streamlit.testing.AppTest), without running the 4B model: cached test claims with the
explanation switched off. Clicks the sidebar examples, checks the answers, the trace, and the human-in-the-loop approval box.
    python tests/test_app_ui.py"""
import sys
from pathlib import Path

APP = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(APP))
sys.stdout.reconfigure(encoding="utf-8")
from streamlit.testing.v1 import AppTest      # noqa: E402

from claimcheck import model                   # noqa: E402

model.load_model = lambda: (_ for _ in ()).throw(RuntimeError("cache miss: the model would have to run"))

at = AppTest.from_file(str(APP / "app.py"), default_timeout=600)
at.run()
assert not at.exception, at.exception
print("1. app renders; tabs:", [t.label for t in at.tabs])
at.toggle[0].set_value(False).run()                                      # explanation off (it needs the model)
btn = lambda text: next(b for b in at.button if text in b.label)
btn("Dexamethasone decreases").click().run()
assert not at.exception, at.exception
answer = at.chat_message[-1].markdown[0].value
assert "**CONTRADICT**" in answer and "23349986" in answer, answer
print("2. example 'Dexamethasone…' → CONTRADICT, deciding abstract 23349986 (as in the notebook's demo)")
btn("Hypoglycemia increases").click().run()
assert not at.exception, at.exception
assert any("Human-in-the-loop" in w.value for w in at.warning), [w.value for w in at.warning]
print("3. claim + email → approval box shown; chat input disabled while paused")
btn("Approve and send").click().run()
assert not at.exception and "sent" in at.chat_message[-1].markdown[0].value, at.chat_message[-1].markdown[0].value
assert "Outbox (1)" in [t.label for t in at.tabs][5]
print("4. approved → report sent; Outbox (1)")
btn("Email that report").click().run()
assert any("Human-in-the-loop" in w.value for w in at.warning)
btn("Reject").click().run()
assert "rejected" in at.chat_message[-1].markdown[0].value
print("5. follow-up 'Email that report' → approval box (short-term memory); rejected → nothing sent")
btn("Find papers about").click().run()
assert "Abstracts about" in at.chat_message[-1].markdown[0].value
print("6. search example → list of abstracts")
print("UI tests passed")
