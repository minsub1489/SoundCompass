#pragma once

#include "CoreMinimal.h"
#include "SoundVisualization/SoundVisualizationSubsystem.h"

// Development and comparison only (spec section 9), so shipping builds carry no socket or CVar code.
#if !UE_BUILD_SHIPPING

class FInternetAddr;
class FSocket;

/**
 * Sends ground-truth source frames to the external halo overlay (HaloOverlay/) as UDP JSON, message v1
 * (Docs/superpowers/specs/2026-11-25-external-sound-halo-overlay-design.md, section 6). Development and
 * comparison only: off unless SoundCompass.ExternalOverlay is 1 (spec section 9).
 */
namespace SoundOverlay
{
/** Authored category -> one of the overlay's 15 classes. */
FString ToOverlayClass(FName Category);

/** Listener-relative frames as one message; only frames that are playing now. CameraPitchDegrees is the
 * game camera's pitch (Unreal convention, + = looking up) so the overlay tilts its ring like the in-game widget. */
FString BuildMessage(const TArray<FSoundCompassSourceFrame>& Frames, double TimeSeconds,
    TOptional<float> CameraPitchDegrees = {});

bool IsEnabled();

/** Commas separate ports; anything that is not a valid port is dropped. */
TArray<int32> ParsePorts(const FString& Text);

TArray<int32> Ports();

class FSender
{
public:
    ~FSender();
    void Send(const FString& Json, const TArray<int32>& Ports);

private:
    FSocket* Socket = nullptr;
    TSharedPtr<FInternetAddr> LoopbackAddr;
};
}

#endif // !UE_BUILD_SHIPPING
