#if WITH_DEV_AUTOMATION_TESTS

#include "SoundVisualization/SoundOverlaySender.h"
#include "Dom/JsonObject.h"
#include "Misc/AutomationTest.h"
#include "Serialization/JsonReader.h"
#include "Serialization/JsonSerializer.h"

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FSoundOverlaySenderTest, "SoundCompass.Overlay.Sender",
    EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)

bool FSoundOverlaySenderTest::RunTest(const FString& Parameters)
{
    using namespace SoundOverlay;

    // Category mapping (spec section 9).
    TestEqual(TEXT("Conversation"), ToOverlayClass(TEXT("Conversation")), FString(TEXT("Voice")));
    TestEqual(TEXT("Alert"), ToOverlayClass(TEXT("Alert")), FString(TEXT("Alarm")));
    TestEqual(TEXT("Throw"), ToOverlayClass(TEXT("Throw")), FString(TEXT("Throwable")));
    TestEqual(TEXT("Ambience"), ToOverlayClass(TEXT("Ambience")), FString(TEXT("Other")));
    TestEqual(TEXT("Jackhammer"), ToOverlayClass(TEXT("Jackhammer")), FString(TEXT("Other")));
    TestEqual(TEXT("Gunshot"), ToOverlayClass(TEXT("Gunshot")), FString(TEXT("Gunshot")));
    TestEqual(TEXT("Dog"), ToOverlayClass(TEXT("Dog")), FString(TEXT("Dog")));
    TestEqual(TEXT("glassbreak"), ToOverlayClass(TEXT("glassbreak")), FString(TEXT("GlassBreak")));
    TestEqual(TEXT("DogBark"), ToOverlayClass(TEXT("DogBark")), FString(TEXT("Dog")));
    TestEqual(TEXT("Campfire"), ToOverlayClass(TEXT("Campfire")), FString(TEXT("Fire")));
    TestEqual(TEXT("HeavyThud"), ToOverlayClass(TEXT("HeavyThud")), FString(TEXT("Impact")));
    TestEqual(TEXT("ItemPickup"), ToOverlayClass(TEXT("ItemPickup")), FString(TEXT("Item")));
    TestEqual(TEXT("WeaponReload"), ToOverlayClass(TEXT("WeaponReload")), FString(TEXT("Reload")));
    TestEqual(TEXT("BulletImpact"), ToOverlayClass(TEXT("BulletImpact")), FString(TEXT("Gunshot")));

    // Every Vehicle keyword from the spec, once in mixed case and once lower case.
    const TCHAR* const VehicleNames[] = {TEXT("Helicopter"), TEXT("Airplane"), TEXT("Aircraft"),
        TEXT("Engine"), TEXT("CarHorn"), TEXT("Traffic")};
    const TCHAR* const VehicleKeywords[] = {TEXT("heli"), TEXT("plane"), TEXT("aircraft"),
        TEXT("engine"), TEXT("car"), TEXT("traffic")};
    for (int32 Index = 0; Index < static_cast<int32>(UE_ARRAY_COUNT(VehicleNames)); ++Index)
    {
        const FString What = FString::Printf(TEXT("Vehicle keyword %s"), VehicleKeywords[Index]);
        TestEqual(*What, ToOverlayClass(FName(VehicleNames[Index])), FString(TEXT("Vehicle")));
        const FString Lower = FString(VehicleNames[Index]).ToLower();
        TestEqual(*FString::Printf(TEXT("Vehicle keyword %s (lower)"), VehicleKeywords[Index]),
            ToOverlayClass(FName(*Lower)), FString(TEXT("Vehicle")));
    }
    // A noise that has no vehicle keyword stays Other.
    TestEqual(TEXT("Rain"), ToOverlayClass(TEXT("Rain")), FString(TEXT("Other")));

    FSoundCompassSourceFrame Playing;
    Playing.SourceId = 7;
    Playing.Category = TEXT("Conversation");
    Playing.AzimuthDegrees = 45.0f;
    Playing.DistanceMeters = 12.0f;
    Playing.ElevationMeters = 1.0f;
    Playing.EstimatedListenerDb = -20.0f;
    Playing.bPlaying = true;
    FSoundCompassSourceFrame Finished = Playing;
    Finished.SourceId = 8;
    Finished.bPlaying = false;

    TSharedPtr<FJsonObject> Root;
    const FString Json = BuildMessage({Playing, Finished}, 12.5);
    TestTrue(TEXT("Message is JSON"), FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(Json), Root) && Root.IsValid());
    if (!Root.IsValid()) { return false; }
    TestEqual(TEXT("v"), Root->GetIntegerField(TEXT("v")), 1);
    TestEqual(TEXT("src"), Root->GetStringField(TEXT("src")), FString(TEXT("ue")));
    TestEqual(TEXT("mode"), Root->GetStringField(TEXT("mode")), FString(TEXT("ground_truth")));
    TestEqual(TEXT("t"), Root->GetNumberField(TEXT("t")), 12.5);
    TestFalse(TEXT("No cam_pitch without a camera"), Root->HasField(TEXT("cam_pitch")));
    TSharedPtr<FJsonObject> Pitched;
    FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(BuildMessage({Playing}, 1.0, -20.0f)), Pitched);
    TestTrue(TEXT("cam_pitch"), Pitched.IsValid() && Pitched->GetNumberField(TEXT("cam_pitch")) == -20.0);
    const TArray<TSharedPtr<FJsonValue>>& Events = Root->GetArrayField(TEXT("events"));
    TestEqual(TEXT("Only playing frames"), Events.Num(), 1);
    if (Events.Num() != 1) { return false; }
    const TSharedPtr<FJsonObject> Event = Events[0]->AsObject();
    TestEqual(TEXT("id"), Event->GetIntegerField(TEXT("id")), 7);
    TestEqual(TEXT("cls"), Event->GetStringField(TEXT("cls")), FString(TEXT("Voice")));
    TestEqual(TEXT("conf"), Event->GetNumberField(TEXT("conf")), 1.0);
    TestEqual(TEXT("az"), Event->GetNumberField(TEXT("az")), 45.0);
    TestEqual(TEXT("fb"), Event->GetNumberField(TEXT("fb")), 1.0);
    TestEqual(TEXT("dist_m"), Event->GetNumberField(TEXT("dist_m")), 12.0);
    TestEqual(TEXT("dist_bin"), Event->GetStringField(TEXT("dist_bin")), FString(TEXT("mid")));
    TestEqual(TEXT("dist_src"), Event->GetStringField(TEXT("dist_src")), FString(TEXT("ue")));
    TestEqual(TEXT("elev_m"), Event->GetNumberField(TEXT("elev_m")), 1.0);
    TestTrue(TEXT("level is (dB + 60) / 60"), FMath::IsNearlyEqual(Event->GetNumberField(TEXT("level")), 40.0 / 60.0, 1e-4));

    const auto ParseOne = [](const FSoundCompassSourceFrame& Frame, double Time)
    {
        TSharedPtr<FJsonObject> One;
        FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(BuildMessage({Frame}, Time)), One);
        return One;
    };
    const auto EventOf = [](const TSharedPtr<FJsonObject>& Message)
    {
        if (!Message.IsValid() || !Message->HasTypedField<EJson::Array>(TEXT("events"))) { return TSharedPtr<FJsonObject>(); }
        const TArray<TSharedPtr<FJsonValue>>& Found = Message->GetArrayField(TEXT("events"));
        return Found.Num() == 1 && Found[0].IsValid() ? Found[0]->AsObject() : TSharedPtr<FJsonObject>();
    };

    // Elevation and time travel through unchanged.
    FSoundCompassSourceFrame Elevated = Playing;
    Elevated.ElevationMeters = -3.5f;
    const TSharedPtr<FJsonObject> ElevatedRoot = ParseOne(Elevated, 41.25);
    const TSharedPtr<FJsonObject> ElevatedEvent = EventOf(ElevatedRoot);
    TestTrue(TEXT("elevated frame present"), ElevatedEvent.IsValid());
    if (ElevatedEvent.IsValid())
    {
        TestEqual(TEXT("negative elev_m"), ElevatedEvent->GetNumberField(TEXT("elev_m")), -3.5);
        TestEqual(TEXT("elevated t"), ElevatedRoot->GetNumberField(TEXT("t")), 41.25);
    }

    // dist_bin edges: near < 5, mid < 15, far at 15 and beyond.
    const auto BinAt = [&EventOf, &ParseOne](float Distance)
    {
        FSoundCompassSourceFrame Frame;
        Frame.SourceId = 1;
        Frame.Category = TEXT("Dog");
        Frame.DistanceMeters = Distance;
        Frame.bPlaying = true;
        const TSharedPtr<FJsonObject> Found = EventOf(ParseOne(Frame, 0.0));
        return Found.IsValid() ? Found->GetStringField(TEXT("dist_bin")) : FString(TEXT("<missing>"));
    };
    TestEqual(TEXT("dist_bin 0"), BinAt(0.0f), FString(TEXT("near")));
    TestEqual(TEXT("dist_bin 4.99"), BinAt(4.99f), FString(TEXT("near")));
    TestEqual(TEXT("dist_bin 5.0"), BinAt(5.0f), FString(TEXT("mid")));
    TestEqual(TEXT("dist_bin 14.99"), BinAt(14.99f), FString(TEXT("mid")));
    TestEqual(TEXT("dist_bin 15.0"), BinAt(15.0f), FString(TEXT("far")));
    TestEqual(TEXT("dist_bin 100"), BinAt(100.0f), FString(TEXT("far")));

    // level: -60 dB is 0, below it clamps to 0, 0 dB is 1.
    const auto LevelAt = [&EventOf, &ParseOne](float Db)
    {
        FSoundCompassSourceFrame Frame;
        Frame.SourceId = 1;
        Frame.Category = TEXT("Dog");
        Frame.EstimatedListenerDb = Db;
        Frame.bPlaying = true;
        const TSharedPtr<FJsonObject> Found = EventOf(ParseOne(Frame, 0.0));
        return Found.IsValid() ? Found->GetNumberField(TEXT("level")) : -1.0;
    };
    TestEqual(TEXT("level at -60 dB"), LevelAt(-60.0f), 0.0);
    TestEqual(TEXT("level below -60 dB clamps to 0"), LevelAt(-100.0f), 0.0);
    TestEqual(TEXT("level at 0 dB"), LevelAt(0.0f), 1.0);
    TestEqual(TEXT("level above 0 dB clamps to 1"), LevelAt(6.0f), 1.0);

    // Port parsing: trimmed, comma separated, invalid entries dropped.
    const auto CheckPorts = [this](const TCHAR* What, const TCHAR* Text, const TArray<int32>& Expected)
    {
        const TArray<int32> Actual = ParsePorts(Text);
        TestEqual(*FString::Printf(TEXT("%s count"), What), Actual.Num(), Expected.Num());
        for (int32 Index = 0; Index < FMath::Min(Actual.Num(), Expected.Num()); ++Index)
        {
            TestEqual(*FString::Printf(TEXT("%s [%d]"), What, Index), Actual[Index], Expected[Index]);
        }
    };
    CheckPorts(TEXT("default"), TEXT("47800"), {47800});
    CheckPorts(TEXT("spaces"), TEXT(" 47800 , 47801 "), {47800, 47801});
    CheckPorts(TEXT("empty"), TEXT(""), {});
    CheckPorts(TEXT("blank parts"), TEXT(",47800,,"), {47800});
    CheckPorts(TEXT("bounds and junk"), TEXT("0,1,65535,65536,-5,abc,12abc,47.9,99999"),
        {1, 65535});
    return true;
}

#endif
