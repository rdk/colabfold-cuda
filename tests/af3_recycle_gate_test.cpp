// Host unit test for af3/src/recycle_gate.h (convergence polish and recycle gate policy).
// Build: g++ -std=c++17 -O2 -Wall -Wextra -Werror tests/af3_recycle_gate_test.cpp -o /tmp/rg_test && /tmp/rg_test
#include <cassert>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>
#include "../af3/src/recycle_gate.h"

int main() {
  using namespace recycle_gate;

  // 1. CLI parsing & refusals
  {
    Config c;
    std::string err;
    assert(parse("probe", c, err) && c.on && c.probe && !c.breaksEarly(0.0) && !c.breaksEarly(0.5));
    assert(parse("0.084:0.45", c, err) && c.on && !c.probe && c.tau2 == 0.084 && c.rhoMax == 0.45 && c.tau3 == 0.0 && c.chainMult == 1.0);
    assert(parse("0.084:0.45:0.070", c, err) && c.tau3 == 0.070 && c.chainMult == 1.0);
    assert(!parse("0.084:0.45:0.070:1.25", c, err));
    assert(!parse("0.084:0.45::1.5", c, err));
    assert(!parse("0.084:0.45:", c, err));
    assert(!parse(" 0.084:0.45", c, err));
    assert(!parse("0x1p-3:0.45", c, err));
    assert(!parse("0.084:0.45:-0.0", c, err));
    assert(!parse("", c, err));
    assert(!parse("0.084", c, err));
    assert(!parse("0:0.45", c, err));
    assert(!parse("-0.1:0.45", c, err));
    assert(!parse("0.084:0", c, err));
    assert(!parse("0.084:1.01", c, err));
    assert(!parse("0.084:0.45:-0.01", c, err));
    assert(!parse("0.084:0.45:0.07:0.99", c, err));
    assert(!parse("0.084:0.45:0.07:1.0:extra", c, err));
    assert(!parse("0.084x:0.45", c, err));
    assert(!parse("nan:0.45", c, err));
  }

  // 2. Legacy tolerance breaksEarly preservation
  {
    Config c;
    assert(c.breaksEarly(0.5));
    assert(!c.breaksEarly(0.0));
    c.polish = true;
    assert(!c.breaksEarly(0.5));
    c.polish = false;
    c.on = true;
    assert(!c.breaksEarly(0.5));
  }

  // 3. Representative 11-row contraction/tolerance cases (tau2=0.084, rhoMax=0.45, tau3=0.070)
  // including rho_2(8jdr) = 0.4709 (> 0.45).
  struct Row {
    const char* id;
    double r1;
    double r2;
    double r3;
    bool drawn;
    Cls expectCls;
    int expectPolish;
  };
  const Row rows[] = {
      // 4 SENS targets: all MUST stay HOLD
      {"ob0_1000", 0.2408 / 0.6069, 0.2408, 0.1800, true,  Cls::Hold, -1},
      {"8phb",     0.0976 / 0.5593, 0.0976, 0.0680, false, Cls::Hold, -1},
      {"8d9z",     0.0865 / 0.5189, 0.0865, 0.0550, true,  Cls::Hold, -1},
      {"8oiv",     0.2508 / 0.9493, 0.2508, 0.2300, false, Cls::Hold, -1},
      // SAFE / proxy targets
      {"9biy",     0.0600 / 0.3676, 0.0600, 0.0350, true,  Cls::Pass2Stop, 3},
      {"8aui",     0.0620 / 0.4342, 0.0620, 0.0380, true,  Cls::Pass2Stop, 3},
      {"7uyn",     0.0920 / 0.3900, 0.0920, 0.0648, true,  Cls::Pass3Stop, 4},
      {"8jdr",     0.0650 / 0.4709, 0.0650, 0.0400, true,  Cls::Hold, -1},
      {"8oko",     0.0700 / 0.5426, 0.0700, 0.0450, true,  Cls::Hold, -1},
      {"7yf2",     0.0720 / 0.5540, 0.0720, 0.0500, true,  Cls::Hold, -1},
      {"7th4",     0.0750 / 0.6236, 0.0750, 0.0520, true,  Cls::Hold, -1},
  };
  Config cfg;
  std::string err;
  assert(parse("0.084:0.45:0.070", cfg, err));
  for (const auto& r : rows) {
    State st;
    // Mandatory polish: classifyPass2 / classifyPass3 NEVER return true directly!
    assert(!classifyPass2(cfg, st, r.r1, r.r2, -1.0, r.drawn, 2, 10));
    if (st.cls == Cls::Pass3Wait) {
      assert(!classifyPass3(cfg, st, r.r3, -1.0, r.drawn, 3, 10));
    }
    if (st.cls != r.expectCls || st.polishAt != r.expectPolish) {
      fprintf(stderr, "FAIL %s: got cls=%s polishAt=%d, expected cls=%s polishAt=%d (rho=%.4f)\n",
              r.id, clsName(st.cls), st.polishAt, clsName(r.expectCls), r.expectPolish, st.rho2);
      return 1;
    }
    if (r.expectPolish >= 0) {
      assert(!wantStop(st, r.expectPolish - 1));
      assert(wantStop(st, r.expectPolish));
    } else {
      assert(!wantStop(st, 3));
      assert(!wantStop(st, 4));
    }
  }

  // 4. Per-chain helper guard & pass==lastPass Hold guard
  {
    State st;
    Config c;
    assert(parse("0.084:0.45:0.070", c, err));
    c.chainMult = 1.2;
    // Global passes (0.060 < 0.084, rho=0.38 <= 0.45), but chain max = 0.105 >= 0.084 * 1.2 = 0.1008 -> HOLD!
    assert(!classifyPass2(c, st, 0.158, 0.060, 0.105, true, 2, 10));
    assert(st.cls == Cls::Hold && st.polishAt == -1);
    // Pass-3 chain guard
    State st2;
    assert(!classifyPass2(c, st2, 0.24, 0.092, 0.095, true, 2, 10));
    assert(st2.cls == Cls::Pass3Wait);
    assert(!classifyPass3(c, st2, 0.060, 0.090, true, 3, 10)); // 0.090 >= 0.070*1.2=0.084
    assert(st2.cls == Cls::Hold && st2.polishAt == -1);
    // pass == lastPass must stay HOLD (never Pass2Stop with polishAt=-1)
    State st3;
    assert(!classifyPass2(c, st3, 0.20, 0.05, -1.0, true, 10, 10));
    assert(st3.cls == Cls::Hold && st3.polishAt == -1);
    State st4;
    st4.cls = Cls::Pass3Wait;
    assert(!classifyPass3(c, st4, 0.05, -1.0, true, 10, 10));
    assert(st4.cls == Cls::Hold && st4.polishAt == -1);
  }

  // 5. drawn==false structural lock even when metrics are tiny
  {
    State st;
    assert(!classifyPass2(cfg, st, 0.20, 0.01, -1.0, false, 2, 10));
    assert(st.cls == Cls::Hold && st.polishAt == -1);
  }

  // 6. Probe mode never stops
  {
    Config pcfg;
    assert(parse("probe", pcfg, err));
    State st;
    assert(!classifyPass2(pcfg, st, 0.20, 0.01, -1.0, true, 2, 10));
    assert(st.cls == Cls::Probe && st.polishAt == -1);
  }

  // 7. Chain spans
  {
    int asym[] = {0, 0, 0, 1, 1, 2};
    auto sp = buildChainSpans(asym, 6);
    assert(sp.size() == 3);
    assert(sp[0].chainId == 0 && sp[0].begin == 0 && sp[0].end == 3);
    assert(sp[1].chainId == 1 && sp[1].begin == 3 && sp[1].end == 5);
    assert(sp[2].chainId == 2 && sp[2].begin == 5 && sp[2].end == 6);
  }

  printf("af3_recycle_gate_test: ALL PASS\n");
  return 0;
}
