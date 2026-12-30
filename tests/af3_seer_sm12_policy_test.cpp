// c++ -std=c++17 -fsyntax-only -DLF_AF3_MAIN_TU=1 tests/af3_seer_sm12_policy_test.cpp
// Set EXPECT_SEER_SM12 and EXPECT_SEER_SM12_AUTO to check a different build configuration.
#include "../af3/src/seer_sm12.h"

#ifndef EXPECT_SEER_SM12
#define EXPECT_SEER_SM12 1
#endif
#ifndef EXPECT_SEER_SM12_AUTO
#define EXPECT_SEER_SM12_AUTO 1
#endif

static_assert(LF_FL8_SP_SEER_SM12 == EXPECT_SEER_SM12);
static_assert(LF_SEER_SM12_AUTO == EXPECT_SEER_SM12_AUTO);

static_assert(!seer::sm12AutoEligible(120, 960, true));
static_assert(seer::sm12AutoEligible(120, 961, true));
static_assert(!seer::sm12AutoEligible(120, 961, false));
static_assert(!seer::sm12AutoEligible(121, 1408, true));
static_assert(!seer::sm12AutoEligible(100, 1408, true));

static_assert(!seer::sm12ExplicitEligible(120, 0, true));
static_assert(seer::sm12ExplicitEligible(120, 1, true));
static_assert(seer::sm12ExplicitEligible(121, 1, true));
static_assert(!seer::sm12ExplicitEligible(121, 1, false));
static_assert(seer::sm12ExplicitEligible(120, 2, false));
static_assert(seer::sm12ExplicitEligible(121, 2, false));
static_assert(!seer::sm12ExplicitEligible(100, 2, true));
