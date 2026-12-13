"""Minimal Streamlit UI for Talent Market Scout supporting both HITL pauses."""

from __future__ import annotations

import json
import uuid
from typing import Any

import streamlit as st
from langgraph.types import Command

from scout import config
from scout.graph import build_graph

st.set_page_config(page_title="Talent market scout")


@st.cache_resource
def get_graph():
    """Compile and cache the LangGraph StateGraph across Streamlit reruns."""
    return build_graph()


def _init_session_state() -> None:
    st.session_state.setdefault("thread_id", str(uuid.uuid4()))
    st.session_state.setdefault("progress_log", [])
    st.session_state.setdefault("interrupt_payload", None)
    st.session_state.setdefault("result_state", None)


def _format_update_line(node_name: str, payload: Any) -> str:
    if node_name == "assess_request" and isinstance(payload, dict):
        decision = payload.get("decision", {})
        return (
            f"assess_request: role={decision.get('role', '')}, "
            f"country={decision.get('country_code', '')}, "
            f"clarify={decision.get('needs_clarification', False)}"
        )
    if node_name == "fetch_postings" and isinstance(payload, dict):
        return (
            f"fetch_postings: {len(payload.get('postings', []))} deduped "
            f"(matches={payload.get('total_matches', 0)}, dups={payload.get('duplicates_removed', 0)})"
        )
    if node_name == "screen_relevance" and isinstance(payload, dict):
        return f"screen_relevance: {len(payload.get('relevant', []))} relevant"
    if node_name == "analyse_batch" and isinstance(payload, dict):
        return (
            f"analyse_batch: +{len(payload.get('batch_results', []))} postings "
            f"(failed={payload.get('failed_postings', 0)})"
        )
    return f"{node_name}: completed"


def _run_graph_stream(app_graph: Any, payload_or_cmd: Any, thread_id: str) -> None:
    """Execute or resume the graph with stream_mode='updates' and update session state."""
    cfg: dict[str, Any] = {
        "configurable": {"thread_id": thread_id},
        "max_concurrency": config.MAX_CONCURRENCY,
    }
    log_entries: list[str] = list(st.session_state["progress_log"])
    with st.status("Running market scout...", expanded=True) as status:
        for chunk in app_graph.stream(payload_or_cmd, cfg, stream_mode="updates"):
            if not isinstance(chunk, dict):
                continue
            for key, value in chunk.items():
                if key == "__interrupt__":
                    continue
                line = _format_update_line(key, value)
                log_entries.append(line)
                st.write(line)
        snapshot = app_graph.get_state(cfg)
        st.session_state["progress_log"] = log_entries
        if snapshot.interrupts:
            st.session_state["interrupt_payload"] = snapshot.interrupts[0].value
            st.session_state["result_state"] = None
            status.update(label="Paused for user input", state="complete")
        else:
            st.session_state["interrupt_payload"] = None
            st.session_state["result_state"] = dict(snapshot.values)
            status.update(label="Market brief ready", state="complete")


_init_session_state()
app_graph = get_graph()

st.title("Talent market scout")
st.caption(f"Thread ID: `{st.session_state['thread_id']}`")

with st.form("scout_request_form"):
    col1, col2 = st.columns(2)
    with col1:
        role = st.text_input("Job role", placeholder="e.g. Data Analyst", key="input_role")
        seniority = st.text_input("Seniority (optional)", placeholder="e.g. senior", key="input_seniority")
        target = st.number_input(
            "Target postings",
            min_value=10,
            max_value=config.MAX_TARGET,
            value=config.TARGET,
            step=10,
            key="input_target",
        )
    with col2:
        location = st.text_input("Location", placeholder="e.g. Bangalore or Texas", key="input_location")
        currency = st.text_input("Output currency (optional)", placeholder="e.g. USD", key="input_currency")
        remote = st.checkbox("Prefer remote roles", key="input_remote")
        auto_approve = st.checkbox("Auto-approve search plan", key="input_auto_approve")

    submitted = st.form_submit_button("Run market scout", type="primary", width="stretch")

if submitted:
    if not role.strip() or not location.strip():
        st.error("Please provide both a job role and a location.")
    else:
        new_thread_id = str(uuid.uuid4())
        st.session_state["thread_id"] = new_thread_id
        st.session_state["progress_log"] = []
        st.session_state["interrupt_payload"] = None
        st.session_state["result_state"] = None

        initial_state = {
            "request": {
                "role": role.strip(),
                "location": location.strip(),
                "seniority": seniority.strip() or None,
                "remote": bool(remote),
                "currency": currency.strip().upper() or None,
                "target": int(target),
            },
            "auto_approve": bool(auto_approve),
        }
        _run_graph_stream(app_graph, initial_state, new_thread_id)

if st.session_state["progress_log"]:
    with st.expander("Run progress", expanded=False):
        for entry in st.session_state["progress_log"]:
            st.text(entry)

interrupt_payload = st.session_state["interrupt_payload"]
if isinstance(interrupt_payload, dict):
    kind = interrupt_payload.get("type")
    tid = st.session_state["thread_id"]

    if kind == "clarify":
        questions = list(interrupt_payload.get("questions", []))
        with st.form(f"clarify_form_{tid}"):
            st.subheader("Clarification needed")
            answers = [
                st.text_input(q, key=f"clarify_{tid}_{idx}")
                for idx, q in enumerate(questions)
            ]
            clarify_submit = st.form_submit_button("Submit answers", type="primary", width="stretch")
        if clarify_submit:
            _run_graph_stream(app_graph, Command(resume=answers), tid)
            st.rerun()

    elif kind == "approve_plan":
        searches = list(interrupt_payload.get("searches", []))
        with st.form(f"approve_form_{tid}"):
            st.subheader("Approve or edit search plan")
            edited_text = st.text_area(
                "Planned searches (JSON list)",
                value=json.dumps(searches, indent=2),
                height=200,
                key=f"plan_json_{tid}",
            )
            btn_col1, btn_col2 = st.columns(2)
            with btn_col1:
                approve_btn = st.form_submit_button("Approve and run", type="primary", width="stretch")
            with btn_col2:
                edit_btn = st.form_submit_button("Run edited searches", width="stretch")
        if approve_btn:
            _run_graph_stream(app_graph, Command(resume={"action": "approve"}), tid)
            st.rerun()
        elif edit_btn:
            try:
                parsed = json.loads(edited_text)
                if isinstance(parsed, dict):
                    parsed = [parsed]
                if not isinstance(parsed, list) or not parsed or not all(isinstance(x, dict) for x in parsed):
                    raise ValueError("Provide a non-empty JSON list of search objects.")
            except (json.JSONDecodeError, ValueError) as exc:
                st.error(f"Invalid search plan JSON: {exc}")
            else:
                _run_graph_stream(app_graph, Command(resume={"action": "edit", "searches": parsed}), tid)
                st.rerun()

result_state = st.session_state["result_state"]
if isinstance(result_state, dict):
    brief_md = str(result_state.get("brief_markdown") or "")
    brief_dict = result_state.get("brief") or {}
    qa_list = result_state.get("qa") or []

    with st.container(horizontal=True):
        st.download_button(
            "Download brief (.md)",
            data=brief_md,
            file_name="brief.md",
            mime="text/markdown",
            width="stretch",
            key="download_brief_md",
        )
        st.download_button(
            "Download brief (.json)",
            data=json.dumps(brief_dict, indent=2),
            file_name="brief.json",
            mime="application/json",
            width="stretch",
            key="download_brief_json",
        )
        st.download_button(
            "Download Q&A (.json)",
            data=json.dumps(qa_list, indent=2),
            file_name="questions.json",
            mime="application/json",
            width="stretch",
            key="download_qa_json",
        )

    if brief_md:
        st.markdown(brief_md)
    else:
        st.info("No brief was produced for this run.")
