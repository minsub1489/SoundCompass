#pragma once

#include <filesystem>
#include <map>
#include <string>
#include <vector>

#include <d2d1.h>
#include <dwrite.h>
#include <wincodec.h>
#include <wrl/client.h>

#include "Geometry.h"
#include "HaloMath.h"
#include "Scene.h"

namespace halo
{
/** "5m" for a closed range ring, "40m+" for the outer dashed one. */
std::wstring RangeRingLabel(float meters, bool openEnded);

struct PaintParams
{
    Vec2 sizePixels;
    float pitchDegrees = 30.0f;
    bool labels = false;
    double now = 0.0;
    float dpiScale = 1.0f;  // monitor DPI / 96; sizes below are in 96-DPI units like the in-game Slate widget
    VehicleIcon vehicleIcon = VehicleIcon::Wheel;
    Palette palette = Palette::Default;
};

/**
 * Direct2D port of USoundHaloWidget::NativePaint (SoundHaloWidget.cpp). Same layout, sizes and colours;
 * the differences for running outside the game are in the design doc, section 8.
 */
class Painter
{
public:
    // Sizes from SoundHaloWidget.h defaults, in pixels on a 900 px tall viewport.
    static constexpr float kRingRadius = 130.0f, kRingThickness = 7.0f, kLevelBulge = 2.0f, kIdleRingOpacity = 0.3f;
    static constexpr float kCameraDistance = 4.5f, kMaxRangeRadius = 2.6f, kEdgeEllipseScale = 0.75f, kNearMarkerRadius = 1.6f;
    static constexpr float kIconSize = 40.0f, kIconOpacity = 0.1f, kFarDistanceMeters = 40.0f, kOnsetWaveSeconds = 0.6f;
    static constexpr float kPointerLength = 0.4f, kVerticalThresholdMeters = 2.0f;

    Painter(ID2D1RenderTarget* target, IWICImagingFactory* wic, const std::filesystem::path& iconsDir);
    bool Ok() const { return ok_; }
    void Paint(const std::vector<Mark>& marks, const PaintParams& params);

    struct Rgba { float r = 0, g = 0, b = 0, a = 0; };

private:
    struct StaticSegment { Microsoft::WRL::ComPtr<ID2D1PathGeometry> geo; Rgba color; float depth = 0.0f; };
    struct StaticLoop
    {
        Microsoft::WRL::ComPtr<ID2D1PathGeometry> shadowGeo, edgeGeo;
        float shadowAlpha = 0.0f, edgeAlpha = 0.0f;
    };
    struct StaticRangeLabel
    {
        Vec2 at;
        Vec2 size;
        Microsoft::WRL::ComPtr<IDWriteTextLayout> layout;
    };
    struct StaticRangeCache
    {
        bool valid = false;
        Vec2 sizePixels{};
        float pitchDegrees = 0.0f;
        float dpiScale = 0.0f;
        bool hasLabels = false;
        std::vector<StaticSegment> segments;
        std::vector<StaticLoop> loops;
        std::vector<StaticRangeLabel> labels;
    };
    struct DynSegment { Vec2 quad[4]; Rgba color; float depth = 0.0f; };
    struct LoopScratch { std::vector<Vec2> outer, inner, outerShadow, innerShadow; std::vector<float> alpha; };
    struct Face { Vec2 tri[3]; Rgba color; float depth = 0.0f; };
    struct SortItem
    {
        float depth = 0.0f;
        enum class Kind { StaticSegment, DynSegment, Face } kind = Kind::StaticSegment;
        int index = 0;
    };

    void Line(Vec2 a, Vec2 b, float width, const Rgba& color, bool round);
    void Polyline(const std::vector<Vec2>& points, float width, const Rgba& color);
    void Triangle(Vec2 a, Vec2 b, Vec2 c, const Rgba& color);
    void FillQuad(const Vec2 quad[4], const Rgba& color);
    Microsoft::WRL::ComPtr<ID2D1PathGeometry> CreateQuadGeometry(const Vec2 quad[4]) const;
    Microsoft::WRL::ComPtr<ID2D1PathGeometry> CreateLoopGeometry(const std::vector<Vec2>& outer,
        const std::vector<Vec2>& inner, const std::vector<float>& alpha, bool filled, float alphaScale, float& outAlpha) const;
    void DrawLoopGeometry(ID2D1PathGeometry* geo, bool filled, float alpha, float strokeWidth);
    void Disc(Vec2 centre, float radius, const Rgba& color);
    void Rect(Vec2 min, Vec2 max, const Rgba& color);
    void Arc(Vec2 centre, float radius, float a0, float a1, float thickness, const Rgba& color);
    Microsoft::WRL::ComPtr<IDWriteTextLayout> MakeTextLayout(const std::wstring& text, IDWriteTextFormat* format,
        Vec2& outSize) const;
    void DrawTextLayout(Vec2 topLeft, IDWriteTextLayout* layout, float alpha);
    void BuildLoopGeometryData(float loopRadius, const std::vector<Rgba>& colors, const std::vector<float>& widths,
        float farAlpha, const geom::View& view, Vec2 centre, float radius, float pixelScale,
        LoopScratch& outLoop, std::vector<DynSegment>& outSegments);
    void EnsureStaticCache(const PaintParams& params, const geom::View& view, Vec2 centre, float radius, float pixelScale);

    bool ok_ = false;
    ID2D1RenderTarget* rt_;
    Microsoft::WRL::ComPtr<ID2D1Factory> factory_;
    Microsoft::WRL::ComPtr<ID2D1SolidColorBrush> brush_;
    Microsoft::WRL::ComPtr<ID2D1StrokeStyle> flat_, round_;
    Microsoft::WRL::ComPtr<IDWriteFactory> dwrite_;
    Microsoft::WRL::ComPtr<IDWriteTextFormat> small_, number_;
    float fontScale_ = 0.0f;
    std::map<std::wstring, Microsoft::WRL::ComPtr<ID2D1Bitmap>> icons_;

    StaticRangeCache staticCache_;
    std::vector<Rgba> ringColors_, loopColors_, loopTints_;
    std::vector<float> ringWidths_, loopWidths_, loopHalves_, loopDepths_;
    std::vector<Vec2> loopPoints_, arcScratch_;
    LoopScratch dynLoop_, cacheLoop_;
    std::vector<DynSegment> dynSegments_, cacheSegments_;
    std::vector<Face> faces_;
    std::vector<SortItem> items_;
    std::vector<geom::MarkerLayout> layoutScratch_;
};
}
