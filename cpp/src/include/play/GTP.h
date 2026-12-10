#ifndef ROOST_PLAY_GTP_H_
#define ROOST_PLAY_GTP_H_

#include <memory>

#include "player/AbstractPlayer.h"

class GTP {
 public:
  explicit GTP(std::shared_ptr<AbstractPlayer> engine);
  void run();

 private:
  std::shared_ptr<AbstractPlayer> engine_;
};

#endif  // ROOST_PLAY_GTP_H_
