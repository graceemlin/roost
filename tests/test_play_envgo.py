"""Unit tests for live Environmental Go board display and coupon stack UI."""

import json
import threading
from typing import Any
import urllib.error
import urllib.request

import pytest

import game
import macros
import play_envgo
import player
import probe_temp


class _FakeGtpClient:
    """Minimal in-memory GTP stub recording commands for session sync tests."""

    def __init__(self, responses: list[str]) -> None:
        self.commands: list[str] = []
        self._responses = list(responses)
        self.closed = False

    def queue_response(self, response: str) -> None:
        """Queues an additional canned ``eval_state`` response."""
        self._responses.append(response)

    def send_command(self, command: str) -> str:
        """Records ``command`` and returns canned ``eval_state`` payloads."""
        self.commands.append(command)
        if command == "eval_state":
            return self._responses.pop(0)
        return ""

    def evaluate(
        self,
        moves: list[tuple[str, str]],
        komi: float,
        coupon_config: game.CouponConfig,
        side_to_move: str,
    ) -> tuple[str, float, float]:
        """Deterministic stub for temperature probing."""
        del moves, komi, side_to_move
        if coupon_config.num_coupons > 0 and coupon_config.top_coupon >= 4.0:
            return ("COUPON", 0.55, 1.0)
        return ("E5", 0.52, 0.5)

    def close(self) -> None:
        """Marks client closed."""
        self.closed = True


def _http_json(
    url: str,
    payload: dict[str, Any] | None = None,
) -> tuple[int, dict[str, Any]]:
    """Issues a GET or POST JSON request and returns ``(status, json_dict)``."""
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="GET" if payload is None else "POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


def test_live_session_board_coupon_undo_and_white_side() -> None:
    """Tests live board moves, coupon updates, undo, resign, and White play."""
    cfg = game.CouponConfig(top_coupon=6.0, coupon_step=0.5, num_coupons=4)
    session = play_envgo.LiveEnvGoSession(
        komi=5.5,
        coupon_config=cfg,
        human_color="b",
        python_playouts=4,
    )

    init_snap = session.snapshot()
    assert init_snap["remaining_coupons"] == 4
    assert init_snap["top_coupon"] == pytest.approx(6.0)
    assert init_snap["coupon_stack_preview"] == [6.0, 5.5, 5.0, 4.5]
    assert not init_snap["pass_legal"]
    assert not init_snap["can_undo"]

    # PASS is illegal while positive coupons remain.
    with pytest.raises(ValueError, match="Illegal move"):
        session.play_human_and_reply("PASS")

    # Play board move E5 and let Python MCTS reply.
    after_e5 = session.play_human_and_reply("E5")
    assert after_e5["board"][4][4] == macros.BLACK
    assert after_e5["turn"] == "b"
    assert len(after_e5["history"]) == 2
    assert after_e5["last_eval"] is not None
    assert after_e5["can_undo"]

    # Take top coupon live and verify Black coupon accounting updates.
    top_before = after_e5["top_coupon"]
    rem_before = after_e5["remaining_coupons"]
    after_coupon = session.play_human_and_reply("COUPON")
    assert after_coupon["black_coupon_sum"] == pytest.approx(top_before)
    assert after_coupon["remaining_coupons"] <= rem_before - 1

    # Non-mutating evaluate_current keeps move history unchanged.
    hist_len = len(after_coupon["history"])
    evaluated = session.evaluate_current()
    assert len(evaluated["history"]) == hist_len
    assert evaluated["last_eval"] is not None

    # Resign ends the game; undo pops only Black's resignation move.
    resigned = session.play_human_and_reply("RESIGN")
    assert resigned["done"]
    assert resigned["result_text"] == "W+R"
    undone_resign = session.undo()
    assert not undone_resign["done"]
    assert undone_resign["turn"] == "b"
    assert len(undone_resign["history"]) == hist_len

    # Start a new game as White: bot opens automatically, undo does not strand.
    as_white = session.new_game("w", 7.5, cfg)
    assert as_white["human_color"] == "w"
    assert as_white["turn"] == "w"
    assert len(as_white["history"]) == 1
    assert not as_white["can_undo"]

    still_white = session.undo()
    assert still_white["turn"] == "w"
    assert len(still_white["history"]) == 1

    # White plays COUPON; undo returns cleanly to White's turn after B's open.
    after_w = session.play_human_and_reply("COUPON")
    assert after_w["turn"] == "w"
    assert len(after_w["history"]) == 3
    undone_w = session.undo()
    assert undone_w["turn"] == "w"
    assert len(undone_w["history"]) == 1


def test_render_board_and_panel_alignment_and_live_updates() -> None:
    """Verifies ASCII board pipe alignment, last-move highlight, and panel."""
    fake_gtp = _FakeGtpClient(["winrate 0.62 score_mean 3.5 best_move COUPON"])
    cfg = game.CouponConfig(top_coupon=8.0, coupon_step=0.5, num_coupons=3)
    session = play_envgo.LiveEnvGoSession(
        komi=6.5,
        coupon_config=cfg,
        human_color="b",
        gtp_client=fake_gtp,  # type: ignore[arg-type]
    )

    snap = session.play_human_and_reply("E5")
    text = play_envgo.render_board_and_panel(snap)
    lines = text.splitlines()
    assert len(lines) == 11

    header_pipe = lines[0].index("|")
    for row_line in lines[1:10]:
        assert row_line.index("|") == header_pipe

    assert "[ TOP: +7.5 pts ]  (2 left)" in text
    assert "W +8" in text
    assert "B 62.0% +3.5 (best COUPON)" in text
    assert "Last move: W COUPON (-8)" in text
    assert "play b E5" in fake_gtp.commands
    assert "play w COUPON" in fake_gtp.commands

    # Undo resyncs GTP back to empty board.
    undone = session.undo()
    assert undone["remaining_coupons"] == 3
    assert undone["coupon_score_diff"] == pytest.approx(0.0)
    assert fake_gtp.commands[-1] == "set_coupons 8 0.5 3"

    # Empty stack shows PASS legal message.
    empty_snap = session.new_game(
        "b",
        7.5,
        game.CouponConfig(top_coupon=0.0, coupon_step=0.5, num_coupons=0),
    )
    empty_text = play_envgo.render_board_and_panel(empty_snap)
    assert "[ EMPTY STACK ]  (0 left)" in empty_text
    assert "PASS is now legal" in empty_text


def test_probe_current_temperature_and_coupon_history_guard() -> None:
    """Checks live temperature probing and rejection after coupon moves."""
    fake_gtp = _FakeGtpClient(["winrate 0.5 score_mean 0 best_move D4"])
    cfg = game.CouponConfig(top_coupon=8.0, coupon_step=0.5, num_coupons=4)
    session = play_envgo.LiveEnvGoSession(
        komi=7.5,
        coupon_config=cfg,
        human_color="b",
        gtp_client=fake_gtp,  # type: ignore[arg-type]
    )

    session.play_human_and_reply("E5")
    temp = session.probe_current_temperature(t_min=0.0, t_max=8.0, step=0.5)
    assert temp["black_temperature"] == pytest.approx(3.75)
    assert temp["white_temperature"] == pytest.approx(3.75)
    assert temp["estimated_temperature"] == pytest.approx(3.75)
    # After probing, GTP must be resynced to the live moves.
    assert fake_gtp.commands[-2:] == ["play b E5", "play w D4"]

    # After taking a coupon, probe_current_temperature raises ValueError.
    fake_gtp.queue_response("winrate 0.5 score_mean 0 best_move F5")
    session.play_human_and_reply("COUPON")
    with pytest.raises(ValueError, match="board-only"):
        session.probe_current_temperature()


def test_web_server_endpoints_update_board_and_coupon_stack() -> None:
    """Tests HTTP GET/POST endpoints of the local live Goban web server."""
    cfg = game.CouponConfig(top_coupon=6.0, coupon_step=0.5, num_coupons=4)
    session = play_envgo.LiveEnvGoSession(
        komi=7.5,
        coupon_config=cfg,
        human_color="b",
        python_playouts=4,
    )
    server = play_envgo.create_web_server(session, host="127.0.0.1", port=0)
    base = f"http://127.0.0.1:{server.server_address[1]}"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        with urllib.request.urlopen(f"{base}/", timeout=5) as resp:
            assert resp.status == 200
            html = resp.read().decode("utf-8")
            assert "Live Coupon Stack" in html
            assert 'id="goban"' in html

        code, state = _http_json(f"{base}/api/state")
        assert code == 200
        assert state["remaining_coupons"] == 4
        assert state["top_coupon"] == pytest.approx(6.0)
        assert state["ko_point"] is None
        assert state["initial_coupon_step"] == pytest.approx(0.5)

        code, moved = _http_json(f"{base}/api/move", {"move": "E5"})
        assert code == 200
        assert moved["board"][4][4] == macros.BLACK
        assert len(moved["history"]) == 2

        code, took = _http_json(f"{base}/api/move", {"move": "COUPON"})
        assert code == 200
        assert took["black_coupon_sum"] > 0.0

        code, eval_snap = _http_json(f"{base}/api/eval", {})
        assert code == 200
        assert eval_snap["last_eval"] is not None

        code, undone = _http_json(f"{base}/api/undo", {})
        assert code == 200
        assert len(undone["history"]) == 2

        code, fresh = _http_json(
            f"{base}/api/new_game",
            {
                "human_color": "b",
                "komi": 5.5,
                "top_coupon": 4.0,
                "coupon_step": 1.0,
                "num_coupons": 4,
            },
        )
        assert code == 200
        assert fresh["komi"] == pytest.approx(5.5)
        assert fresh["top_coupon"] == pytest.approx(4.0)
        assert fresh["remaining_coupons"] == 4

        code, probed = _http_json(f"{base}/api/probe_temp", {})
        assert code == 200
        assert "estimated_temperature" in probed
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_web_server_rejects_invalid_and_oversized_requests_atomically() -> None:
    """Verifies bad/overflowing/oversized requests return 400 safely."""
    cfg = game.CouponConfig(top_coupon=6.0, coupon_step=0.5, num_coupons=4)
    session = play_envgo.LiveEnvGoSession(
        komi=7.5,
        coupon_config=cfg,
        human_color="b",
        python_playouts=4,
    )
    session.play_human_and_reply("E5")
    server = play_envgo.create_web_server(session, host="127.0.0.1", port=0)
    base = f"http://127.0.0.1:{server.server_address[1]}"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        code, err = _http_json(f"{base}/api/move", {"move": "PASS"})
        assert code == 400
        assert "error" in err

        for payload in (
            {"num_coupons": True},
            {"komi": 1e39, "human_color": "w"},
            {"num_coupons": 100, "human_color": "w"},
        ):
            code, bad = _http_json(f"{base}/api/new_game", payload)
            assert code == 400
            assert "error" in bad

        # Ongoing session must remain completely uncorrupted.
        code, state = _http_json(f"{base}/api/state")
        assert code == 200
        assert state["human_color"] == "b"
        assert state["komi"] == pytest.approx(7.5)
        assert state["initial_num_coupons"] == 4
        assert len(state["history"]) == 2

        code, oversized = _http_json(f"{base}/api/move", {"move": "A" * 70000})
        assert code == 400
        assert "error" in oversized
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_bot_reply_failure_rolls_back_and_resign_clears_stale_eval() -> None:
    """Checks rollback on bot error/NONE and terminal eval on human resign."""
    fake_gtp = _FakeGtpClient(
        [
            "winrate 0.70 score_mean 4.0 best_move D4",
            "winrate 0.50 score_mean 0.0 best_move NONE",
        ]
    )
    cfg = game.CouponConfig(top_coupon=6.0, coupon_step=0.5, num_coupons=4)
    session = play_envgo.LiveEnvGoSession(
        komi=7.5,
        coupon_config=cfg,
        human_color="b",
        gtp_client=fake_gtp,  # type: ignore[arg-type]
    )

    after_first = session.play_human_and_reply("E5")
    assert after_first["last_eval"]["winrate"] == pytest.approx(0.70)

    # Engine returning NONE on non-terminal state rolls back Black's move.
    with pytest.raises(RuntimeError, match="NONE"):
        session.play_human_and_reply("F5")
    rolled = session.snapshot()
    assert rolled["turn"] == "b"
    assert rolled["board"][4][5] == macros.EMPTY
    assert len(rolled["history"]) == 2
    assert rolled["last_eval"]["winrate"] == pytest.approx(0.70)

    # Human resign updates last_eval to terminal W+R instead of keeping 0.70.
    resigned = session.play_human_and_reply("RESIGN")
    assert resigned["done"]
    assert resigned["last_eval"]["winrate"] == pytest.approx(0.0)
    assert resigned["last_eval"]["best_move"] == "NONE"


def test_ko_point_none_when_inactive_and_coords_when_active() -> None:
    """Verifies ko_point is None normally and [row, col] during active ko."""
    cfg = game.CouponConfig(top_coupon=0.0, coupon_step=0.5, num_coupons=0)
    session = play_envgo.LiveEnvGoSession(
        komi=7.5, coupon_config=cfg, human_color="b", python_playouts=2
    )
    assert session.snapshot()["ko_point"] is None

    # Build a simple ko capture at E5 (row=4, col=4):
    # B at E6, E4, F5; W at D6, D4, C5, E5 (surrounding stones keep outside
    # liberties). Playing B D5 captures the single stone W at E5 -> ko [4, 4].
    setup = [
        ("b", "E6"),
        ("w", "D6"),
        ("b", "E4"),
        ("w", "D4"),
        ("b", "F5"),
        ("w", "C5"),
        ("b", "A1"),
        ("w", "E5"),
    ]
    fake_gtp = _FakeGtpClient([])
    ko_session = play_envgo.LiveEnvGoSession(
        komi=7.5,
        coupon_config=cfg,
        human_color="b",
        gtp_client=fake_gtp,  # type: ignore[arg-type]
    )
    for color, tok in setup:
        ko_session.state.move(probe_temp.gtp_move_to_action(color, tok))
    assert ko_session.snapshot()["ko_point"] is None

    # Black captures W at E5 (row=4, col=4) by playing D5 (row=4, col=3).
    ko_session.state.move(probe_temp.gtp_move_to_action("b", "D5"))
    assert ko_session.snapshot()["ko_point"] == [4, 4]


def test_init_prevents_subprocess_leak_on_validation_or_sync_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Ensures failed __init__ never leaks a spawned GTP subprocess."""
    spawned: list[_FakeGtpClient] = []

    def _fake_ctor(*args: Any, **kwargs: Any) -> _FakeGtpClient:
        del args, kwargs

        class _FailingSyncClient(_FakeGtpClient):
            def send_command(self, command: str) -> str:
                raise RuntimeError(f"boom on {command}")

        client = _FailingSyncClient([])
        spawned.append(client)
        return client

    monkeypatch.setattr(probe_temp, "GtpProbeClient", _fake_ctor)

    # Validation failure must happen BEFORE spawning GtpProbeClient.
    with pytest.raises(ValueError):
        play_envgo.LiveEnvGoSession(
            coupon_config=game.CouponConfig(12.0, 0.5, 99),
            engine_cmd="dummy",
        )
    with pytest.raises(ValueError, match="c_score"):
        play_envgo.LiveEnvGoSession(c_score=-0.1, engine_cmd="dummy")
    assert not spawned

    # Sync failure after spawn must close the spawned client.
    with pytest.raises(RuntimeError, match="boom"):
        play_envgo.LiveEnvGoSession(engine_cmd="dummy")
    assert len(spawned) == 1
    assert spawned[0].closed


def test_input_player_supports_coupon_and_enforces_pass_legality(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verifies InputPlayer accepts COUPON and blocks illegal PASS/COUPON."""
    cfg = game.CouponConfig(top_coupon=5.0, coupon_step=0.5, num_coupons=1)
    state = game.Game(
        board_size=macros.BOARD_SIZE, komi=7.5, gui=False, coupon_config=cfg
    )
    human = player.InputPlayer(macros.BOARD_SIZE, macros.BLACK)

    inputs = iter(["PASS", "COUPON"])
    monkeypatch.setattr("builtins.input", lambda: next(inputs))
    act = human.get_move(state)
    assert act.type == macros.COUPON

    state.move(act)
    white_human = player.InputPlayer(macros.BOARD_SIZE, macros.WHITE)
    white_inputs = iter(["COUPON", "PASS"])
    monkeypatch.setattr("builtins.input", lambda: next(white_inputs))
    white_act = white_human.get_move(state)
    assert white_act.type == macros.PASS
