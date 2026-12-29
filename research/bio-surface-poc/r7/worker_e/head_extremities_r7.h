#pragma once
// AETHERA BIO-SURFACE R7 — Worker E (Gate G4) Umbrella Geometry Header
#include "head_core_r7.h"
#include "head_eye_beak_r7.h"
#include "feet_scales_r7.h"

namespace aethera::r7::worker_e {

inline ExtremitySceneR7 build_head_and_feet_scene_r7() {
    ExtremitySceneR7 scene;
    detail::appendHighResComb(scene.opaqueMesh);
    detail::appendHeadSkinAndWattles(scene.opaqueMesh);
    detail::appendRealEyeAndEyelids(scene.opaqueMesh, scene.corneaMesh);
    detail::appendSculptedBeakWithNostrils(scene.opaqueMesh);
    detail::appendHeadPlumageTransition(scene.opaqueMesh);
    detail::appendDetailedLegAndFoot(scene.opaqueMesh, -1);
    detail::appendDetailedLegAndFoot(scene.opaqueMesh, +1);
    detail::appendStudioGround(scene.opaqueMesh);
    return scene;
}

} // namespace aethera::r7::worker_e
