#ifndef ROOST_PLAY_GTP_H_
#define ROOST_PLAY_GTP_H_

#include <iostream>
#include <memory>

#include "player/AbstractPlayer.h"

class GTP {
 public:
  explicit GTP(std::shared_ptr<AbstractPlayer> engine);

  // Runs the interactive GTP v2 command loop using std::cin/cout/cerr.
  void run();

  // Runs the GTP v2 command loop against injectable streams (for testing).
  void run(std::istream& in, std::ostream& out, std::ostream& err);

 private:
  std::shared_ptr<AbstractPlayer> engine_;
};

#endif  // ROOST_PLAY_GTP_H_
