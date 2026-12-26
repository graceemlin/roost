#include "play/GTP.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <exception>
#include <iomanip>
#include <ios>
#include <iostream>
#include <locale>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "game/Action.h"
#include "game/GameState.h"
#include "game/game_defs.h"
#include "player/AbstractPlayer.h"

namespace {

constexpr float kDefaultGtpKomi = 7.5f;
constexpr float kScoreDrawEps = 1e-4f;

const std::vector<std::string>& SupportedCommands() {
  static const std::vector<std::string> kCommands = {
      "boardsize",     "clear_board", "eval_state",    "final_score",
      "genmove",       "kgs-chat",    "known_command", "komi",
      "list_commands", "name",        "play",          "protocol_version",
      "quit",          "set_coupons", "set_playouts",  "show_coupons",
      "showboard",     "undo",        "version",
  };
  return kCommands;
}

std::string FormatGtpFloat(float value) {
  if (std::abs(value) < 1e-6f) {
    return "0";
  }
  std::ostringstream oss;
  oss.imbue(std::locale::classic());
  oss << std::fixed << std::setprecision(4) << value;
  std::string str = oss.str();
  while (!str.empty() && str.back() == '0') {
    str.pop_back();
  }
  if (!str.empty() && str.back() == '.') {
    str.pop_back();
  }
  if (str == "-0" || str.empty()) {
    return "0";
  }
  return str;
}

std::string FormatSignedFloat(float value) {
  const std::string mag = FormatGtpFloat(std::abs(value));
  if (mag == "0") {
    return "0";
  }
  return (value > 0.0f ? "+" : "-") + mag;
}

std::string FormatGtpScore(const game::GameState& state, bool resigned) {
  if (resigned) {
    return state.winner() == game::Color::kBlack ? "B+R" : "W+R";
  }
  const float score = state.score();
  if (std::abs(score) <= kScoreDrawEps) {
    return "0";
  }
  if (score > 0.0f) {
    return "B+" + FormatGtpFloat(std::abs(score));
  }
  return "W+" + FormatGtpFloat(std::abs(score));
}

std::string FormatMoveToken(const game::Action& action) {
  // Action::to_gtp_string() returns "= <TOKEN>\n".
  std::string gtp = action.to_gtp_string();
  if (gtp.size() >= 2 && gtp[0] == '=' && gtp[1] == ' ') {
    gtp.erase(0, 2);
  }
  while (!gtp.empty() && (gtp.back() == '\n' || gtp.back() == '\r')) {
    gtp.pop_back();
  }
  return gtp;
}

bool IsStarPoint(int row, int col) {
  return (row == 4 && col == 4) ||
         ((row == 2 || row == 6) && (col == 2 || col == 6));
}

std::string FormatCouponStackPreview(const game::GameState& state) {
  const int rem = state.get_remaining_coupons();
  if (rem <= 0) {
    return "(empty)";
  }
  const float top = state.get_top_coupon();
  const float step = state.get_coupon_step();
  constexpr int kMaxPreview = 5;
  constexpr float kCouponZeroSnapEps = 1e-4f;
  const int shown = std::min(rem, kMaxPreview);
  std::string out = "[" + FormatGtpFloat(top) + "]";
  for (int i = 1; i < shown; ++i) {
    float next_val = top - static_cast<float>(i) * step;
    if (next_val < kCouponZeroSnapEps) {
      next_val = 0.0f;
    }
    out += " " + FormatGtpFloat(next_val);
  }
  if (rem > kMaxPreview) {
    out += " ...";
  }
  return out;
}

std::string FormatBoardAndPanel(const game::GameState& state,
                                const std::vector<game::Action>& history,
                                float last_wr, float last_score_mean,
                                bool has_eval) {
  int last_row = -1;
  int last_col = -1;
  std::string last_move_str = "none";
  bool resigned = false;
  if (!history.empty()) {
    const game::Action& last = history.back();
    const std::string color_prefix =
        (last.get_color() == game::Color::kBlack) ? "B " : "W ";
    last_move_str = color_prefix + FormatMoveToken(last);
    if (last.get_type() == game::ActionType::kPlay) {
      last_row = last.get_x();
      last_col = last.get_y();
    } else if (last.get_type() == game::ActionType::kResign) {
      resigned = true;
    }
  }

  std::string turn_line;
  if (state.done()) {
    turn_line =
        "Turn:      Game Over (" + FormatGtpScore(state, resigned) + ")";
  } else if (state.get_turn() == game::Color::kBlack) {
    turn_line = "Turn:      Black (X)";
  } else {
    turn_line = "Turn:      White (O)";
  }

  const float diff = state.get_coupon_score_diff();
  std::string diff_line;
  if (std::abs(diff) < 1e-6f) {
    diff_line = "Diff:      0 (even)";
  } else if (diff > 0.0f) {
    diff_line = "Diff:      B +" + FormatGtpFloat(diff);
  } else {
    diff_line = "Diff:      W +" + FormatGtpFloat(std::abs(diff));
  }

  std::string eval_line = "Eval:      (run eval_state or genmove)";
  if (has_eval) {
    eval_line = "Eval:      B " + FormatGtpFloat(last_wr * 100.0f) +
                "% (score " + FormatSignedFloat(last_score_mean) + ")";
  }

  const bool pass_blocked =
      state.get_remaining_coupons() > 0 && state.get_top_coupon() > 0.0f;
  std::string pass_line;
  if (state.done()) {
    pass_line = "PASS:      n/a (game over)";
  } else if (pass_blocked) {
    pass_line = "PASS:      disabled (coupons > 0)";
  } else {
    pass_line = "PASS:      legal";
  }

  const std::vector<std::string> panel = {
      turn_line,
      "Komi:      " + FormatGtpFloat(state.get_komi()),
      "Coupons:   " + std::to_string(state.get_remaining_coupons()) +
          " left (step " + FormatGtpFloat(state.get_coupon_step()) + ")",
      "Stack:     " + FormatCouponStackPreview(state),
      diff_line,
      "Last move: " + last_move_str,
      eval_line,
      "Turn #:    " + std::to_string(state.get_num_turns()),
      pass_line,
  };

  const game::Color* board = state.get_board(0);
  std::ostringstream oss;
  oss << "    A B C D E F G H J    | Environmental Go\n";
  for (int row = 0; row < game::kBoardSize; ++row) {
    const int gtp_row = game::kBoardSize - row;
    oss << ' ' << gtp_row << ' ';
    for (int col = 0; col < game::kBoardSize; ++col) {
      if (row == last_row && col == last_col) {
        oss << '(';
      } else if (row == last_row && col == last_col + 1) {
        oss << ')';
      } else {
        oss << ' ';
      }
      const game::Color stone = board[row * game::kBoardSize + col];
      if (stone == game::Color::kBlack) {
        oss << 'X';
      } else if (stone == game::Color::kWhite) {
        oss << 'O';
      } else if (IsStarPoint(row, col)) {
        oss << '+';
      } else {
        oss << '.';
      }
    }
    if (row == last_row && last_col == game::kBoardSize - 1) {
      oss << ')';
    } else {
      oss << ' ';
    }
    oss << ' ' << gtp_row << " | " << panel[static_cast<std::size_t>(row)]
        << '\n';
  }
  oss << "    A B C D E F G H J";
  return oss.str();
}

bool ParseColor(const std::string& token, game::Color* color) {
  if (token == "b" || token == "black") {
    *color = game::Color::kBlack;
    return true;
  }
  if (token == "w" || token == "white") {
    *color = game::Color::kWhite;
    return true;
  }
  return false;
}

bool ParseStrictFloat(const std::string& token, float* out) {
  try {
    std::size_t pos = 0;
    const float val = std::stof(token, &pos);
    if (pos != token.size() || !std::isfinite(val)) {
      return false;
    }
    *out = val;
    return true;
  } catch (const std::exception&) {
    return false;
  }
}

bool ParseStrictInt(const std::string& token, int* out) {
  try {
    std::size_t pos = 0;
    const int val = std::stoi(token, &pos);
    if (pos != token.size()) {
      return false;
    }
    *out = val;
    return true;
  } catch (const std::exception&) {
    return false;
  }
}

bool IsAllDigits(const std::string& token) {
  return !token.empty() &&
         std::all_of(token.begin(), token.end(),
                     [](unsigned char ch) { return std::isdigit(ch) != 0; });
}

void WriteOk(std::ostream& out, const std::string& cmd_id,
             const std::string& payload = {}) {
  out << '=' << cmd_id;
  if (!payload.empty()) {
    out << ' ' << payload;
  }
  out << "\n\n" << std::flush;
}

void WriteErr(std::ostream& out, const std::string& cmd_id,
              const std::string& message) {
  out << '?' << cmd_id << ' ' << message << "\n\n" << std::flush;
}

bool RebuildState(float komi, const game::CouponConfig& coupons,
                  const std::vector<game::Action>& history,
                  game::GameState* rebuilt) {
  game::GameState candidate(komi, coupons);
  for (const game::Action& act : history) {
    if (candidate.done() || act.get_color() != candidate.get_turn() ||
        !candidate.is_legal_action(act)) {
      return false;
    }
    candidate.move(act);
  }
  *rebuilt = std::move(candidate);
  return true;
}

}  // namespace

GTP::GTP(std::shared_ptr<AbstractPlayer> engine) : engine_(std::move(engine)) {
  if (engine_ == nullptr) {
    throw std::invalid_argument("GTP requires a non-null engine");
  }
}

void GTP::run() { run(std::cin, std::cout, std::cerr); }

void GTP::run(std::istream& in, std::ostream& out, std::ostream& err) {
  float configured_komi = kDefaultGtpKomi;
  game::CouponConfig configured_coupons{};
  game::GameState state(configured_komi, configured_coupons);
  std::vector<game::Action> history;
  float last_wr = 0.5f;
  float last_score_mean = 0.0f;
  bool has_eval = false;

  std::string raw_line;
  std::string playout_log;
  bool done = false;

  while (!done && std::getline(in, raw_line)) {
    // Strip GTP comments ('#') and carriage returns.
    const std::size_t comment_pos = raw_line.find('#');
    if (comment_pos != std::string::npos) {
      raw_line.erase(comment_pos);
    }
    std::string normalized;
    normalized.reserve(raw_line.size());
    for (const unsigned char ch : raw_line) {
      if (ch == '\t' || ch == '\r') {
        normalized.push_back(' ');
      } else if (ch >= 32 && ch != 127) {
        normalized.push_back(static_cast<char>(std::tolower(ch)));
      }
    }

    std::istringstream iss(normalized);
    std::vector<std::string> tokens;
    std::string tok;
    while (iss >> tok) {
      tokens.push_back(tok);
    }
    if (tokens.empty()) {
      continue;
    }

    std::string cmd_id;
    std::size_t idx = 0;
    if (IsAllDigits(tokens[0])) {
      cmd_id = tokens[0];
      idx = 1;
      if (idx >= tokens.size()) {
        continue;
      }
    }

    const std::string& cmd = tokens[idx];
    const std::size_t nargs = tokens.size() - idx - 1;
    err << "received: " << normalized << '\n';

    try {
      if (cmd == "protocol_version") {
        if (nargs != 0) {
          WriteErr(out, cmd_id, "protocol_version takes no arguments");
          continue;
        }
        WriteOk(out, cmd_id, "2");
      } else if (cmd == "name") {
        if (nargs != 0) {
          WriteErr(out, cmd_id, "name takes no arguments");
          continue;
        }
        WriteOk(out, cmd_id, "Roost-EnvGo");
      } else if (cmd == "version") {
        if (nargs != 0) {
          WriteErr(out, cmd_id, "version takes no arguments");
          continue;
        }
        WriteOk(out, cmd_id, "1.0");
      } else if (cmd == "known_command") {
        if (nargs != 1) {
          WriteErr(out, cmd_id, "expected 1 argument");
          continue;
        }
        const auto& cmds = SupportedCommands();
        const bool known =
            std::find(cmds.begin(), cmds.end(), tokens[idx + 1]) != cmds.end();
        WriteOk(out, cmd_id, known ? "true" : "false");
      } else if (cmd == "list_commands") {
        if (nargs != 0) {
          WriteErr(out, cmd_id, "list_commands takes no arguments");
          continue;
        }
        std::string list_str;
        const auto& cmds = SupportedCommands();
        for (std::size_t i = 0; i < cmds.size(); ++i) {
          if (i > 0) {
            list_str.push_back('\n');
          }
          list_str += cmds[i];
        }
        WriteOk(out, cmd_id, list_str);
      } else if (cmd == "boardsize") {
        int size = 0;
        if (nargs != 1 || !ParseStrictInt(tokens[idx + 1], &size)) {
          WriteErr(out, cmd_id, "invalid boardsize");
          continue;
        }
        if (size != game::kBoardSize) {
          WriteErr(out, cmd_id, "unacceptable size");
          continue;
        }
        history.clear();
        state = game::GameState(configured_komi, configured_coupons);
        engine_->reset();
        last_wr = 0.5f;
        last_score_mean = 0.0f;
        has_eval = false;
        WriteOk(out, cmd_id);
      } else if (cmd == "clear_board") {
        if (nargs != 0) {
          WriteErr(out, cmd_id, "clear_board takes no arguments");
          continue;
        }
        history.clear();
        state = game::GameState(configured_komi, configured_coupons);
        engine_->reset();
        last_wr = 0.5f;
        last_score_mean = 0.0f;
        has_eval = false;
        WriteOk(out, cmd_id);
      } else if (cmd == "komi") {
        float new_komi = 0.0f;
        if (nargs != 1 || !ParseStrictFloat(tokens[idx + 1], &new_komi)) {
          WriteErr(out, cmd_id, "invalid komi");
          continue;
        }
        game::GameState rebuilt;
        if (!RebuildState(new_komi, configured_coupons, history, &rebuilt)) {
          WriteErr(out, cmd_id, "failed to apply komi to current game");
          continue;
        }
        configured_komi = new_komi;
        state = std::move(rebuilt);
        engine_->reset();
        last_wr = 0.5f;
        last_score_mean = 0.0f;
        has_eval = false;
        WriteOk(out, cmd_id);
      } else if (cmd == "set_coupons") {
        float top = 0.0f;
        float step = 0.0f;
        int count = 0;
        if (nargs != 3 || !ParseStrictFloat(tokens[idx + 1], &top) ||
            !ParseStrictFloat(tokens[idx + 2], &step) ||
            !ParseStrictInt(tokens[idx + 3], &count)) {
          WriteErr(out, cmd_id,
                   "usage: set_coupons <top_float> <step_float> <count_int>");
          continue;
        }
        const game::CouponConfig next_cfg{top, step, count};
        game::GameState rebuilt;
        try {
          if (!RebuildState(configured_komi, next_cfg, history, &rebuilt)) {
            WriteErr(out, cmd_id,
                     "cannot apply coupon stack to incompatible move history");
            continue;
          }
        } catch (const std::invalid_argument& e) {
          WriteErr(out, cmd_id, e.what());
          continue;
        }
        configured_coupons = next_cfg;
        state = std::move(rebuilt);
        engine_->reset();
        last_wr = 0.5f;
        last_score_mean = 0.0f;
        has_eval = false;
        WriteOk(out, cmd_id);
      } else if (cmd == "set_playouts") {
        int new_playouts = 0;
        if (nargs != 1 || !ParseStrictInt(tokens[idx + 1], &new_playouts) ||
            new_playouts < 1) {
          WriteErr(out, cmd_id, "invalid playouts");
          continue;
        }
        engine_->set_playouts(new_playouts);
        WriteOk(out, cmd_id);
      } else if (cmd == "undo") {
        if (nargs != 0) {
          WriteErr(out, cmd_id, "undo takes no arguments");
          continue;
        }
        if (history.empty()) {
          WriteErr(out, cmd_id, "cannot undo");
          continue;
        }
        std::vector<game::Action> trimmed(history.begin(), history.end() - 1);
        game::GameState rebuilt;
        if (!RebuildState(configured_komi, configured_coupons, trimmed,
                          &rebuilt)) {
          WriteErr(out, cmd_id, "cannot undo");
          continue;
        }
        history = std::move(trimmed);
        state = std::move(rebuilt);
        engine_->reset();
        last_wr = 0.5f;
        last_score_mean = 0.0f;
        has_eval = false;
        WriteOk(out, cmd_id);
      } else if (cmd == "show_coupons") {
        if (nargs != 0) {
          WriteErr(out, cmd_id, "show_coupons takes no arguments");
          continue;
        }
        const std::string payload =
            "top " + FormatGtpFloat(state.get_top_coupon()) + " step " +
            FormatGtpFloat(state.get_coupon_step()) + " remaining " +
            std::to_string(state.get_remaining_coupons()) + " diff " +
            FormatGtpFloat(state.get_coupon_score_diff());
        WriteOk(out, cmd_id, payload);
      } else if (cmd == "showboard") {
        if (nargs != 0) {
          WriteErr(out, cmd_id, "showboard takes no arguments");
          continue;
        }
        WriteOk(out, cmd_id,
                "\n" + FormatBoardAndPanel(state, history, last_wr,
                                           last_score_mean, has_eval));
      } else if (cmd == "play") {
        if (nargs != 2) {
          WriteErr(out, cmd_id, "usage: play <b|w> <coord|pass|coupon|resign>");
          continue;
        }
        const std::string action_cmd =
            "play " + tokens[idx + 1] + " " + tokens[idx + 2];
        const game::Action action = game::Action::from_action(action_cmd);
        if (state.done()) {
          WriteErr(out, cmd_id, "game is already finished");
          continue;
        }
        if (action.get_color() != state.get_turn()) {
          WriteErr(out, cmd_id, "wrong color to move");
          continue;
        }
        if (!state.is_legal_action(action)) {
          WriteErr(out, cmd_id, "illegal move");
          continue;
        }
        state.move(action);
        history.push_back(action);
        has_eval = false;
        WriteOk(out, cmd_id);
      } else if (cmd == "genmove") {
        game::Color requested = game::Color::kEmpty;
        if (nargs != 1 || !ParseColor(tokens[idx + 1], &requested)) {
          WriteErr(out, cmd_id, "usage: genmove <b|w>");
          continue;
        }
        if (state.done()) {
          WriteErr(out, cmd_id, "game is already finished");
          continue;
        }
        if (requested != state.get_turn()) {
          WriteErr(out, cmd_id, "wrong color to move");
          continue;
        }
        playout_log.clear();
        const game::Action action = engine_->get_move(state, &playout_log);
        last_wr = engine_->get_wr(state);
        last_score_mean = engine_->get_score_mean(state);
        has_eval = true;
        err << playout_log;
        state.move(action);
        history.push_back(action);
        WriteOk(out, cmd_id, FormatMoveToken(action));
      } else if (cmd == "eval_state") {
        if (nargs != 0) {
          WriteErr(out, cmd_id, "eval_state takes no arguments");
          continue;
        }
        if (state.done()) {
          float term_wr = 0.5f;
          if (state.winner() == game::Color::kBlack) {
            term_wr = 1.0f;
          } else if (state.winner() == game::Color::kWhite) {
            term_wr = 0.0f;
          }
          const bool resigned =
              !history.empty() &&
              history.back().get_type() == game::ActionType::kResign;
          float term_score = state.score();
          if (resigned) {
            term_score = (state.winner() == game::Color::kBlack) ? 1.0f : -1.0f;
          }
          last_wr = term_wr;
          last_score_mean = term_score;
          has_eval = true;
          WriteOk(out, cmd_id,
                  "winrate " + FormatGtpFloat(term_wr) + " score_mean " +
                      FormatGtpFloat(term_score) + " best_move NONE");
        } else {
          playout_log.clear();
          const AbstractPlayer::EvalResult eval =
              engine_->eval_state(state, &playout_log);
          last_wr = eval.winrate;
          last_score_mean = eval.score_mean;
          has_eval = true;
          err << playout_log;
          WriteOk(out, cmd_id,
                  "winrate " + FormatGtpFloat(last_wr) + " score_mean " +
                      FormatGtpFloat(last_score_mean) + " best_move " +
                      FormatMoveToken(eval.best_move));
        }
      } else if (cmd == "final_score") {
        if (nargs != 0) {
          WriteErr(out, cmd_id, "final_score takes no arguments");
          continue;
        }
        const bool resigned = !history.empty() && history.back().get_type() ==
                                                      game::ActionType::kResign;
        WriteOk(out, cmd_id, FormatGtpScore(state, resigned));
      } else if (cmd == "kgs-chat") {
        if (nargs >= 3 &&
            (tokens[idx + 3] == "wr" || tokens[idx + 3] == "score")) {
          WriteOk(out, cmd_id,
                  "winrate (for black) is " + FormatGtpFloat(last_wr * 100.0f) +
                      "% score_mean is " + FormatGtpFloat(last_score_mean));
        } else {
          WriteOk(out, cmd_id, "Roost EnvGo GTP engine active.");
        }
      } else if (cmd == "quit") {
        if (nargs != 0) {
          WriteErr(out, cmd_id, "quit takes no arguments");
          continue;
        }
        done = true;
        WriteOk(out, cmd_id);
      } else {
        WriteErr(out, cmd_id, "unknown command");
      }
    } catch (const std::exception& e) {
      WriteErr(out, cmd_id, e.what());
    }
  }
}
