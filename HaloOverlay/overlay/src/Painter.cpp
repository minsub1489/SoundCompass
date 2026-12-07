#include "Painter.h"

#include <algorithm>
#include <cmath>
#include <limits>

#include "Geometry.h"

using Microsoft::WRL::ComPtr;

namespace halo
{
namespace
{
using Rgba = Painter::Rgba;

float Lerp(float a, float b, float t) { return a + (b - a) * t; }
Vec2 Lerp(Vec2 a, Vec2 b, double t) { return a + (b - a) * t; }
Rgba Lerp(const Rgba& a, const Rgba& b, float t) { return {Lerp(a.r, b.r, t), Lerp(a.g, b.g, t), Lerp(a.b, b.b, t), Lerp(a.a, b.a, t)}; }
Rgba WithAlpha(Rgba c, float a) { c.a = a; return c; }
float SmoothStep(float lo, float hi, float x)
{
    if (x <= lo) { return 0.0f; }
    if (x >= hi) { return 1.0f; }
    const float t = (x - lo) / (hi - lo);
    return t * t * (3.0f - 2.0f * t);
}
Vec2 SafeNormal(Vec2 v)
{
    const double length = Length(v);
    return length > 1e-9 ? v * (1.0 / length) : Vec2{};
}
Vec3 Cross(Vec3 a, Vec3 b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }

/** Scale saturation and value in HSV, like FLinearColor::LinearRGBToHSV round trips in the widget. */
Rgba Desaturate(const Rgba& c, float saturation, float value = 1.0f)
{
    const float maxC = std::max({c.r, c.g, c.b}), minC = std::min({c.r, c.g, c.b});
    float h = 0.0f;
    const float delta = maxC - minC;
    if (delta > 1e-6f)
    {
        if (maxC == c.r) { h = std::fmod((c.g - c.b) / delta, 6.0f); }
        else if (maxC == c.g) { h = (c.b - c.r) / delta + 2.0f; }
        else { h = (c.r - c.g) / delta + 4.0f; }
        if (h < 0.0f) { h += 6.0f; }
    }
    const float s = (maxC > 1e-6f ? delta / maxC : 0.0f) * saturation;
    const float v = maxC * value;
    const float chroma = v * s;
    const float x = chroma * (1.0f - std::fabs(std::fmod(h, 2.0f) - 1.0f));
    float r = 0, g = 0, b = 0;
    switch (static_cast<int>(h) % 6)
    {
    case 0: r = chroma; g = x; break;
    case 1: r = x; g = chroma; break;
    case 2: g = chroma; b = x; break;
    case 3: g = x; b = chroma; break;
    case 4: r = x; b = chroma; break;
    default: r = chroma; b = x; break;
    }
    const float m = v - chroma;
    return {r + m, g + m, b + m, c.a};
}

Rgba ColorOf(const std::string& cls, Palette palette = Palette::Default)
{
    const ClassStyle style = StyleOf(cls, palette);
    return {style.r, style.g, style.b, 1.0f};
}

Rgba StyledColorOf(const Mark& mark, Palette palette)
{
    Rgba base = ColorOf(mark.cls, palette);
    if (mark.muffled > 0.35f)
    {
        // Match the in-game UE occlusion grey-out cue when high frequencies above 1.5 kHz are attenuated.
        const float t = SmoothStep(0.35f, 0.85f, mark.muffled);
        base = Desaturate(base, Lerp(1.0f, 0.28f, t), Lerp(1.0f, 0.80f, t));
    }
    return base;
}

float ThreatOf(const Mark& mark) { return std::clamp(StyleOf(mark.cls).baseImportance, 0.0f, 1.0f); }

/** Newest measured level, 0.2..1 (the analyzer's level is already the dB-mapped 0..1 value). */
float LevelOf(const Mark& mark)
{
    const auto& trail = mark.trail;
    return std::clamp(trail.Count > 0 ? trail.Sample(trail.Count - 1) : 0.0f, 0.2f, 1.0f);
}

/** Newest envelope sample relative to the retained peak. */
float PulseOf(const Mark& mark)
{
    const auto& trail = mark.trail;
    if (trail.Count == 0) { return 1.0f; }
    float peak = 0.0f;
    for (int i = 0; i < trail.Count; ++i) { peak = std::max(peak, trail.Sample(i)); }
    return peak > 0.0f ? trail.Sample(trail.Count - 1) / peak : 1.0f;
}

float HorizontalMeters(const Mark& mark)
{
    const float d = mark.distM.value_or(0.0f);
    const float e = mark.elevM.value_or(0.0f);
    return std::sqrt(std::max(0.0f, d * d - e * e));
}

/** 1 for a sound on the listener's horizontal plane, 0 straight above or below. */
float HorizontalShare(const Mark& mark)
{
    if (!mark.distM || !mark.elevM || *mark.distM <= 1e-4f) { return 1.0f; }
    const float ratio = *mark.elevM / *mark.distM;
    return std::sqrt(std::max(0.0f, 1.0f - ratio * ratio));
}

/** "GlassBreak" -> "Glass Break". */
std::wstring DisplayName(const std::string& cls)
{
    std::wstring out;
    for (size_t i = 0; i < cls.size(); ++i)
    {
        if (i > 0 && std::isupper(static_cast<unsigned char>(cls[i])) && std::islower(static_cast<unsigned char>(cls[i - 1]))) { out += L' '; }
        out += static_cast<wchar_t>(cls[i]);
    }
    return out;
}

D2D1_POINT_2F P(Vec2 v) { return D2D1::Point2F(static_cast<float>(v.x), static_cast<float>(v.y)); }
}

std::wstring RangeRingLabel(float meters, bool openEnded)
{
    return std::to_wstring(static_cast<int>(meters)) + (openEnded ? L"m+" : L"m");
}

Painter::Painter(ID2D1RenderTarget* target, IWICImagingFactory* wic, const std::filesystem::path& iconsDir) : rt_(target)
{
    if (!rt_) { return; }
    rt_->GetFactory(&factory_);
    if (!factory_ || FAILED(rt_->CreateSolidColorBrush(D2D1::ColorF(1, 1, 1, 1), &brush_))) { return; }
    const auto stroke = [&](D2D1_CAP_STYLE cap, ComPtr<ID2D1StrokeStyle>& out)
    {
        return SUCCEEDED(factory_->CreateStrokeStyle(
            D2D1::StrokeStyleProperties(cap, cap, cap, D2D1_LINE_JOIN_ROUND), nullptr, 0, &out));
    };
    if (!stroke(D2D1_CAP_STYLE_FLAT, flat_) || !stroke(D2D1_CAP_STYLE_ROUND, round_)) { return; }
    if (FAILED(DWriteCreateFactory(DWRITE_FACTORY_TYPE_SHARED, __uuidof(IDWriteFactory),
            reinterpret_cast<IUnknown**>(dwrite_.GetAddressOf()))) || !dwrite_)
    {
        return;
    }
    ok_ = true;

    if (!wic) { return; }
    // The team's icons, same names as IconFor in SoundHaloWidget.cpp; missing files fall back to the wave glyph.
    for (const wchar_t* name : {L"Airplane", L"Bullet", L"Dog", L"Door", L"Fire", L"Footprint", L"GlassBreak",
                                L"Grenade", L"Impact", L"Item", L"Reload", L"Throw", L"Unknown", L"Voice", L"Wheel"})
    {
            ComPtr<IWICBitmapDecoder> decoder;
            ComPtr<IWICBitmapFrameDecode> frame;
            ComPtr<IWICFormatConverter> converter;
            ComPtr<ID2D1Bitmap> bitmap;
            const std::wstring path = (iconsDir / (std::wstring(name) + L".png")).wstring();
            if (FAILED(wic->CreateDecoderFromFilename(path.c_str(), nullptr, GENERIC_READ, WICDecodeMetadataCacheOnLoad, &decoder)) ||
                FAILED(decoder->GetFrame(0, &frame)) || FAILED(wic->CreateFormatConverter(&converter)) ||
                FAILED(converter->Initialize(frame.Get(), GUID_WICPixelFormat32bppPBGRA, WICBitmapDitherTypeNone, nullptr, 0.0,
                    WICBitmapPaletteTypeCustom)) ||
                FAILED(rt_->CreateBitmapFromWicBitmap(converter.Get(), nullptr, &bitmap))) { continue; }
            icons_[name] = bitmap;
        }
}

void Painter::Line(Vec2 a, Vec2 b, float width, const Rgba& c, bool round)
{
    if (c.a <= 0.0f || width <= 0.0f) { return; }
    brush_->SetColor(D2D1::ColorF(c.r, c.g, c.b, c.a));
    rt_->DrawLine(P(a), P(b), brush_.Get(), width, round ? round_.Get() : flat_.Get());
}

void Painter::Polyline(const std::vector<Vec2>& points, float width, const Rgba& c)
{
    if (points.size() < 2 || c.a <= 0.0f) { return; }
    ComPtr<ID2D1PathGeometry> path;
    ComPtr<ID2D1GeometrySink> sink;
    if (FAILED(factory_->CreatePathGeometry(&path)) || FAILED(path->Open(&sink))) { return; }
    sink->BeginFigure(P(points[0]), D2D1_FIGURE_BEGIN_HOLLOW);
    for (size_t i = 1; i < points.size(); ++i) { sink->AddLine(P(points[i])); }
    sink->EndFigure(D2D1_FIGURE_END_OPEN);
    sink->Close();
    brush_->SetColor(D2D1::ColorF(c.r, c.g, c.b, c.a));
    rt_->DrawGeometry(path.Get(), brush_.Get(), width, round_.Get());
}

void Painter::Triangle(Vec2 a, Vec2 b, Vec2 c, const Rgba& color)
{
    if (color.a <= 0.0f) { return; }
    ComPtr<ID2D1PathGeometry> path;
    ComPtr<ID2D1GeometrySink> sink;
    if (FAILED(factory_->CreatePathGeometry(&path)) || FAILED(path->Open(&sink))) { return; }
    sink->BeginFigure(P(a), D2D1_FIGURE_BEGIN_FILLED);
    sink->AddLine(P(b));
    sink->AddLine(P(c));
    sink->EndFigure(D2D1_FIGURE_END_CLOSED);
    sink->Close();
    brush_->SetColor(D2D1::ColorF(color.r, color.g, color.b, color.a));
    rt_->FillGeometry(path.Get(), brush_.Get());
}

ComPtr<ID2D1PathGeometry> Painter::CreateQuadGeometry(const Vec2 quad[4]) const
{
    ComPtr<ID2D1PathGeometry> path;
    ComPtr<ID2D1GeometrySink> sink;
    if (FAILED(factory_->CreatePathGeometry(&path)) || FAILED(path->Open(&sink))) { return nullptr; }
    sink->BeginFigure(P(quad[0]), D2D1_FIGURE_BEGIN_FILLED);
    sink->AddLine(P(quad[1]));
    sink->AddLine(P(quad[2]));
    sink->AddLine(P(quad[3]));
    sink->EndFigure(D2D1_FIGURE_END_CLOSED);
    sink->Close();
    return path;
}

void Painter::FillQuad(const Vec2 quad[4], const Rgba& color)
{
    if (color.a <= 0.0f) { return; }
    ComPtr<ID2D1PathGeometry> path = CreateQuadGeometry(quad);
    if (!path) { return; }
    brush_->SetColor(D2D1::ColorF(color.r, color.g, color.b, color.a));
    rt_->FillGeometry(path.Get(), brush_.Get());
}

ComPtr<ID2D1PathGeometry> Painter::CreateLoopGeometry(const std::vector<Vec2>& outer, const std::vector<Vec2>& inner,
    const std::vector<float>& alpha, bool filled, float alphaScale, float& outAlpha) const
{
    float sum = 0.0f;
    const size_t count = alpha.size();
    size_t visible = 0;
    size_t start = count;
    for (size_t i = 0; i < count; ++i)
    {
        if (alpha[i] <= 0.0f) { continue; }
        sum += alpha[i];
        ++visible;
        if (start == count && alpha[(i + count - 1) % count] <= 0.0f) { start = i; }
    }
    if (visible == 0) { outAlpha = 0.0f; return nullptr; }
    const bool whole = visible == count;
    if (whole) { start = 0; }

    ComPtr<ID2D1PathGeometry> path;
    ComPtr<ID2D1GeometrySink> sink;
    if (FAILED(factory_->CreatePathGeometry(&path)) || FAILED(path->Open(&sink))) { outAlpha = 0.0f; return nullptr; }
    sink->SetFillMode(D2D1_FILL_MODE_ALTERNATE);
    const auto edge = [&](const std::vector<Vec2>& line, size_t from, size_t segmentsInRun, bool closed)
    {
        sink->BeginFigure(P(line[from]), filled ? D2D1_FIGURE_BEGIN_FILLED : D2D1_FIGURE_BEGIN_HOLLOW);
        for (size_t k = 1; k <= segmentsInRun; ++k) { sink->AddLine(P(line[(from + k) % count])); }
        sink->EndFigure(closed ? D2D1_FIGURE_END_CLOSED : D2D1_FIGURE_END_OPEN);
    };
    for (size_t i = start, done = 0; done < count;)
    {
        if (alpha[i] <= 0.0f) { i = (i + 1) % count; ++done; continue; }
        size_t run = 0;
        while (done + run < count && alpha[(i + run) % count] > 0.0f) { ++run; }
        if (whole)
        {
            edge(outer, 0, count - 1, true);
            edge(inner, 0, count - 1, true); // alternate fill: the band between the two closed edges
        }
        else if (filled)
        {
            sink->BeginFigure(P(outer[i]), D2D1_FIGURE_BEGIN_FILLED);
            for (size_t k = 1; k <= run; ++k) { sink->AddLine(P(outer[(i + k) % count])); }
            for (size_t k = run + 1; k-- > 0;) { sink->AddLine(P(inner[(i + k) % count])); }
            sink->EndFigure(D2D1_FIGURE_END_CLOSED);
        }
        else
        {
            edge(outer, i, run, false);
            edge(inner, i, run, false);
        }
        i = (i + run) % count;
        done += run;
    }
    sink->Close();
    outAlpha = alphaScale * sum / visible;
    return path;
}

void Painter::DrawLoopGeometry(ID2D1PathGeometry* geo, bool filled, float alpha, float strokeWidth)
{
    if (!geo || alpha <= 0.0f) { return; }
    brush_->SetColor(D2D1::ColorF(0, 0, 0, alpha));
    if (filled) { rt_->FillGeometry(geo, brush_.Get()); }
    else { rt_->DrawGeometry(geo, brush_.Get(), strokeWidth, round_.Get()); }
}

void Painter::Disc(Vec2 centre, float radius, const Rgba& c)
{
    if (c.a <= 0.0f) { return; }
    brush_->SetColor(D2D1::ColorF(c.r, c.g, c.b, c.a));
    rt_->FillEllipse(D2D1::Ellipse(P(centre), radius, radius), brush_.Get());
}

void Painter::Rect(Vec2 min, Vec2 max, const Rgba& c)
{
    if (c.a <= 0.0f) { return; }
    brush_->SetColor(D2D1::ColorF(c.r, c.g, c.b, c.a));
    rt_->FillRectangle(D2D1::RectF(static_cast<float>(min.x), static_cast<float>(min.y), static_cast<float>(max.x),
        static_cast<float>(max.y)), brush_.Get());
}

void Painter::Arc(Vec2 centre, float radius, float a0, float a1, float thickness, const Rgba& c)
{
    arcScratch_.clear();
    for (int i = 0; i <= 10; ++i)
    {
        const double theta = Lerp(a0, a1, i / 10.0f);
        arcScratch_.push_back(centre + Vec2{std::cos(theta), std::sin(theta)} * radius);
    }
    Polyline(arcScratch_, thickness, c);
}

ComPtr<IDWriteTextLayout> Painter::MakeTextLayout(const std::wstring& text, IDWriteTextFormat* format,
    Vec2& outSize) const
{
    outSize = {};
    if (!dwrite_ || !format) { return nullptr; }
    ComPtr<IDWriteTextLayout> layout;
    DWRITE_TEXT_METRICS metrics{};
    if (FAILED(dwrite_->CreateTextLayout(text.c_str(), static_cast<UINT32>(text.size()), format, 4096, 4096, &layout)) ||
        FAILED(layout->GetMetrics(&metrics))) { return nullptr; }
    outSize = {metrics.widthIncludingTrailingWhitespace, metrics.height};
    return layout;
}

void Painter::DrawTextLayout(Vec2 topLeft, IDWriteTextLayout* layout, float alpha)
{
    if (!ok_ || !layout || alpha <= 0.0f) { return; }
    brush_->SetColor(D2D1::ColorF(0.95f, 0.97f, 1.0f, alpha));
    rt_->DrawTextLayout(P(topLeft), layout, brush_.Get());
}

void Painter::BuildLoopGeometryData(float loopRadius, const std::vector<Rgba>& colors, const std::vector<float>& widths,
    float farAlpha, const geom::View& view, Vec2 centre, float radius, float pixelScale,
    LoopScratch& outLoop, std::vector<DynSegment>& outSegments)
{
    using namespace geom;
    const size_t count = colors.size();
    loopPoints_.resize(count);
    loopHalves_.resize(count);
    loopDepths_.resize(count);
    loopTints_.resize(count);
    for (size_t i = 0; i < count; ++i)
    {
        const Projected p = Project(RingPoint(360.0f * i / count) * loopRadius, view);
        const float farAmount = FarAmount(p.depth, view);
        Rgba color = Desaturate(colors[i], Lerp(1.0f, 0.45f, farAmount));
        color.a *= Lerp(1.0f, farAlpha, farAmount);
        loopPoints_[i] = centre + p.screen * radius;
        loopHalves_[i] = 0.5f * widths[i] * std::min(p.scale, 1.5f) * pixelScale;
        loopTints_[i] = color;
        loopDepths_[i] = p.depth;
    }

    outLoop.outer.clear();
    outLoop.inner.clear();
    outLoop.outerShadow.clear();
    outLoop.innerShadow.clear();
    outLoop.alpha.clear();
    outLoop.outer.reserve(count);
    outLoop.inner.reserve(count);
    outLoop.outerShadow.reserve(count);
    outLoop.innerShadow.reserve(count);
    outLoop.alpha.reserve(count);

    for (size_t i = 0; i < count; ++i)
    {
        const Vec2 tangent = loopPoints_[(i + 1) % count] - loopPoints_[(i + count - 1) % count];
        const Vec2 normal = SafeNormal(Vec2{-tangent.y, tangent.x});
        outLoop.outer.push_back(loopPoints_[i] + normal * loopHalves_[i]);
        outLoop.inner.push_back(loopPoints_[i] - normal * loopHalves_[i]);
        outLoop.outerShadow.push_back(loopPoints_[i] + normal * (loopHalves_[i] + 5.5));
        outLoop.innerShadow.push_back(loopPoints_[i] - normal * (loopHalves_[i] + 5.5));
    }
    for (size_t i = 0; i < count; ++i)
    {
        const size_t next = (i + 1) % count;
        const Rgba color = Lerp(loopTints_[i], loopTints_[next], 0.5f);
        outLoop.alpha.push_back(color.a);
        outSegments.push_back({{outLoop.outer[i], outLoop.outer[next], outLoop.inner[next], outLoop.inner[i]},
            color, 0.5f * (loopDepths_[i] + loopDepths_[next])});
    }
}

void Painter::EnsureStaticCache(const PaintParams& params, const geom::View& view, Vec2 centre, float radius, float pixelScale)
{
    using namespace geom;
    const bool geometryMatches = staticCache_.valid &&
        staticCache_.sizePixels.x == params.sizePixels.x &&
        staticCache_.sizePixels.y == params.sizePixels.y &&
        staticCache_.pitchDegrees == params.pitchDegrees &&
        staticCache_.dpiScale == params.dpiScale;
    const bool needLabels = params.labels && small_;
    if (geometryMatches && (!needLabels || staticCache_.hasLabels)) { return; }

    if (!geometryMatches)
    {
        staticCache_.segments.clear();
        staticCache_.loops.clear();
        staticCache_.labels.clear();
        staticCache_.sizePixels = params.sizePixels;
        staticCache_.pitchDegrees = params.pitchDegrees;
        staticCache_.dpiScale = params.dpiScale;
        staticCache_.hasLabels = false;

        const auto addRangeRing = [&](float rangeRadius, bool dashed, const std::wstring& label)
        {
            constexpr int kSegments = 120;
            loopColors_.clear();
            loopColors_.reserve(kSegments);
            for (int i = 0; i < kSegments; ++i)
            {
                loopColors_.push_back({0.85f, 0.95f, 1.0f, dashed && (i / 2) % 2 == 1 ? 0.0f : 0.28f});
            }
            loopWidths_.assign(kSegments, 2.0f);
            cacheSegments_.clear();
            BuildLoopGeometryData(rangeRadius, loopColors_, loopWidths_, 0.5f, view, centre, radius, pixelScale,
                cacheLoop_, cacheSegments_);
            for (const DynSegment& seg : cacheSegments_)
            {
                if (seg.color.a <= 0.0f) { continue; }
                StaticSegment cached;
                cached.geo = CreateQuadGeometry(seg.quad);
                if (!cached.geo) { continue; }
                cached.color = seg.color;
                cached.depth = seg.depth;
                staticCache_.segments.push_back(std::move(cached));
            }
            StaticLoop cachedLoop;
            cachedLoop.shadowGeo = CreateLoopGeometry(cacheLoop_.outerShadow, cacheLoop_.innerShadow, cacheLoop_.alpha,
                true, 0.22f, cachedLoop.shadowAlpha);
            cachedLoop.edgeGeo = CreateLoopGeometry(cacheLoop_.outer, cacheLoop_.inner, cacheLoop_.alpha,
                false, 0.5f, cachedLoop.edgeAlpha);
            staticCache_.loops.push_back(std::move(cachedLoop));

            StaticRangeLabel lbl;
            lbl.at = centre + Project(RingPoint(145.0f) * rangeRadius, view).screen * radius;
            staticCache_.labels.push_back(std::move(lbl));
            (void)label;
        };

        for (const float meters : {5.0f, 15.0f, 30.0f})
        {
            const float rangeRadius = DistanceToRadius(meters, kMaxRangeRadius);
            if (rangeRadius < kMaxRangeRadius - 0.15f)
            {
                addRangeRing(rangeRadius, false, std::to_wstring(static_cast<int>(meters)) + L"m");
            }
        }
        addRangeRing(kMaxRangeRadius, true,
            std::to_wstring(static_cast<int>(RadiusToDistance(kMaxRangeRadius) / 5.0f) * 5) + L"m+");
        staticCache_.valid = true;
    }

    if (needLabels && !staticCache_.hasLabels)
    {
        std::vector<std::wstring> texts;
        for (const float meters : {5.0f, 15.0f, 30.0f})
        {
            const float rangeRadius = DistanceToRadius(meters, kMaxRangeRadius);
            if (rangeRadius < kMaxRangeRadius - 0.15f) { texts.push_back(std::to_wstring(static_cast<int>(meters)) + L"m"); }
        }
        texts.push_back(std::to_wstring(static_cast<int>(RadiusToDistance(kMaxRangeRadius) / 5.0f) * 5) + L"m+");
        for (size_t i = 0; i < staticCache_.labels.size() && i < texts.size(); ++i)
        {
            staticCache_.labels[i].layout = MakeTextLayout(texts[i], small_.Get(), staticCache_.labels[i].size);
        }
        staticCache_.hasLabels = true;
    }
}

void Painter::Paint(const std::vector<Mark>& marks, const PaintParams& params)
{
    if (!ok_ || !rt_ || !factory_ || !brush_) { return; }
    using namespace geom;
    const Vec2 size = params.sizePixels;
    if (size.x <= 0.0 || size.y <= 0.0) { return; }
    const Vec2 centre = size * 0.5;
    // Slate units are 96-DPI pixels; the widget caps its scale at 1 on tall viewports.
    const float dpi = std::max(0.5f, params.dpiScale);
    const float pixelScale = std::min(1.0f, static_cast<float>(size.y / dpi / 900.0)) * dpi;
    const float radius = kRingRadius * pixelScale;
    const View view{params.pitchDegrees, kCameraDistance};
    const auto toScreen = [&](const Projected& p) { return centre + p.screen * radius; };

    if (fontScale_ != pixelScale && dwrite_)
    {
        fontScale_ = pixelScale;
        small_.Reset();
        number_.Reset();
        staticCache_.hasLabels = false;
        // Slate font sizes are points at 96 DPI: 11 pt and 13 pt bold.
        if (FAILED(dwrite_->CreateTextFormat(L"Segoe UI", nullptr, DWRITE_FONT_WEIGHT_BOLD, DWRITE_FONT_STYLE_NORMAL,
                DWRITE_FONT_STRETCH_NORMAL, 11.0f * 96.0f / 72.0f * pixelScale, L"", &small_)) ||
            FAILED(dwrite_->CreateTextFormat(L"Segoe UI", nullptr, DWRITE_FONT_WEIGHT_BOLD, DWRITE_FONT_STYLE_NORMAL,
                DWRITE_FONT_STRETCH_NORMAL, 13.0f * 96.0f / 72.0f * pixelScale, L"", &number_)))
        {
            small_.Reset();
            number_.Reset();
        }
    }

    EnsureStaticCache(params, view, centre, radius, pixelScale);

    // The nearest sound lights the ring fully; sounds without a distance never count as nearest.
    int nearest = -1;
    for (size_t i = 0; i < marks.size(); ++i)
    {
        if (marks[i].distM && (nearest < 0 || *marks[i].distM < *marks[nearest].distM)) { nearest = static_cast<int>(i); }
    }
    constexpr int kRingSegments = 160;
    ringColors_.clear();
    ringWidths_.clear();
    ringColors_.reserve(kRingSegments);
    ringWidths_.reserve(kRingSegments);
    for (int i = 0; i < kRingSegments; ++i)
    {
        const float bearing = 360.0f * i / kRingSegments;
        Rgba color{0.85f, 0.95f, 1.0f, kIdleRingOpacity};
        float bulge = 0.0f;
        for (size_t s = 0; s < marks.size(); ++s)
        {
            const Mark& mark = marks[s];
            const float delta = static_cast<float>(std::fabs(AngleDiff(bearing, mark.az)));
            const float weight = SmoothStep(0.0f, 1.0f, std::clamp(1.0f - delta / 40.0f, 0.0f, 1.0f)) * mark.alpha *
                (static_cast<int>(s) == nearest ? 1.0f : 0.75f) * HorizontalShare(mark) * HorizontalShare(mark);
            if (weight <= 0.0f) { continue; }
            const float threat = (mark.pending || mark.stage == EventStage::Direction || mark.cls == "Unknown")
                ? 0.35f : ThreatOf(mark);
            const Rgba markColor = (mark.pending || mark.stage == EventStage::Direction || mark.cls == "Unknown")
                ? Rgba{0.85f, 0.95f, 1.0f, 1.0f} : StyledColorOf(mark, params.palette);
            color = Lerp(color, markColor, std::min(1.0f, weight * Lerp(1.0f, 1.8f, threat)));
            bulge = std::max(bulge, weight * LevelOf(mark) * (0.4f + 0.6f * PulseOf(mark)) * Lerp(0.6f, 1.3f, threat));
        }
        ringColors_.push_back(color);
        ringWidths_.push_back(kRingThickness * (1.0f + kLevelBulge * bulge));
    }
    dynSegments_.clear();
    BuildLoopGeometryData(1.0f, ringColors_, ringWidths_, 0.4f, view, centre, radius, pixelScale, dynLoop_, dynSegments_);

    // ---- Pointers: a shaded tetrahedron per marked non-pending sound with a distance, standing between the range rings.
    faces_.clear();
    const Vec3 cameraAt = CameraPosition(view);
    const Vec3 light = Normalized(Vec3{-0.3, 0.35, 1.0});
    for (const Mark& mark : marks)
    {
        if (!mark.marker || mark.pending || !mark.distM) { continue; }
        const float horizontal = HorizontalMeters(mark);
        const Vec3 aim = PointerDirection(mark.az, horizontal, mark.elevM.value_or(0.0f));
        const float threat = ThreatOf(mark);
        const float length = kPointerLength * Lerp(0.85f, 1.2f, threat);
        const float width = 0.2f * kPointerLength;
        const Vec3 base = RingPoint(mark.az) * std::max(1.04f, DistanceToRadius(horizontal, kMaxRangeRadius));
        const Vec3 side = Normalized(std::fabs(aim.z) > 0.95 ? Cross(aim, Vec3{1, 0, 0}) : Cross(aim, Vec3{0, 0, 1}));
        const Vec3 lift = Cross(side, aim);
        const Vec3 corners[4] = {base + aim * length, base + lift * width,
            base + (lift * -0.5 + side * 0.866) * width, base + (lift * -0.5 - side * 0.866) * width};
        const Vec3 centroid = (corners[0] + corners[1] + corners[2] + corners[3]) * 0.25;
        static constexpr int kFaces[4][3] = {{0, 1, 2}, {0, 2, 3}, {0, 3, 1}, {1, 3, 2}};
        const Rgba color = StyledColorOf(mark, params.palette);
        for (const auto& f : kFaces)
        {
            const Vec3 a = corners[f[0]], b = corners[f[1]], c = corners[f[2]];
            const Vec3 faceCentre = (a + b + c) * (1.0 / 3.0);
            Vec3 normal = Normalized(Cross(b - a, c - a));
            if (Dot(normal, faceCentre - centroid) < 0.0) { normal = normal * -1.0; }
            if (Dot(normal, cameraAt - faceCentre) <= 0.0) { continue; } // convex: back faces never show
            const Projected pa = Project(a, view), pb = Project(b, view), pc = Project(c, view);
            const float depth = (pa.depth + pb.depth + pc.depth) / 3.0f;
            const float shade = 0.35f + 0.65f * static_cast<float>(std::max(0.0, Dot(normal, light)));
            Rgba lit = Lerp(Rgba{0, 0, 0, 1}, color, shade);
            lit.a = mark.alpha * Lerp(1.0f, 0.45f, FarAmount(depth, view));
            faces_.push_back({{toScreen(pa), toScreen(pb), toScreen(pc)}, lit, depth});
        }
    }

    // Painter's order, far first: the near half of the ring covers pointers behind the listener.
    items_.clear();
    items_.reserve(staticCache_.segments.size() + dynSegments_.size() + faces_.size());
    for (size_t i = 0; i < staticCache_.segments.size(); ++i)
    {
        items_.push_back({staticCache_.segments[i].depth, SortItem::Kind::StaticSegment, static_cast<int>(i)});
    }
    for (size_t i = 0; i < dynSegments_.size(); ++i)
    {
        items_.push_back({dynSegments_[i].depth, SortItem::Kind::DynSegment, static_cast<int>(i)});
    }
    for (size_t i = 0; i < faces_.size(); ++i)
    {
        items_.push_back({faces_[i].depth, SortItem::Kind::Face, static_cast<int>(i)});
    }
    std::stable_sort(items_.begin(), items_.end(), [](const SortItem& l, const SortItem& r) { return l.depth > r.depth; });

    float dynShadowAlpha = 0.0f, dynEdgeAlpha = 0.0f;
    ComPtr<ID2D1PathGeometry> dynShadowGeo = CreateLoopGeometry(dynLoop_.outerShadow, dynLoop_.innerShadow,
        dynLoop_.alpha, true, 0.22f, dynShadowAlpha);
    ComPtr<ID2D1PathGeometry> dynEdgeGeo = CreateLoopGeometry(dynLoop_.outer, dynLoop_.inner,
        dynLoop_.alpha, false, 0.5f, dynEdgeAlpha);

    for (const StaticLoop& loop : staticCache_.loops) { DrawLoopGeometry(loop.shadowGeo.Get(), true, loop.shadowAlpha, 0.0f); }
    DrawLoopGeometry(dynShadowGeo.Get(), true, dynShadowAlpha, 0.0f);

    bool aliased = false;
    for (const SortItem& item : items_)
    {
        if (item.kind != SortItem::Kind::Face)
        {
            if (!aliased)
            {
                rt_->SetAntialiasMode(D2D1_ANTIALIAS_MODE_ALIASED);
                aliased = true;
            }
            if (item.kind == SortItem::Kind::StaticSegment)
            {
                const StaticSegment& s = staticCache_.segments[static_cast<size_t>(item.index)];
                brush_->SetColor(D2D1::ColorF(s.color.r, s.color.g, s.color.b, s.color.a));
                rt_->FillGeometry(s.geo.Get(), brush_.Get());
            }
            else
            {
                const DynSegment& s = dynSegments_[static_cast<size_t>(item.index)];
                FillQuad(s.quad, s.color);
            }
            continue;
        }
        if (aliased)
        {
            rt_->SetAntialiasMode(D2D1_ANTIALIAS_MODE_PER_PRIMITIVE);
            aliased = false;
        }
        const Face& f = faces_[static_cast<size_t>(item.index)];
        const Vec2 mid = (f.tri[0] + f.tri[1] + f.tri[2]) * (1.0 / 3.0);
        const auto grow = [&](Vec2 v) { return v + SafeNormal(v - mid) * 1.2; };
        Triangle(grow(f.tri[0]), grow(f.tri[1]), grow(f.tri[2]), Rgba{0, 0, 0, 0.6f * f.color.a});
        Triangle(f.tri[0], f.tri[1], f.tri[2], f.color);
    }
    if (aliased) { rt_->SetAntialiasMode(D2D1_ANTIALIAS_MODE_PER_PRIMITIVE); }

    for (const StaticLoop& loop : staticCache_.loops) { DrawLoopGeometry(loop.edgeGeo.Get(), false, loop.edgeAlpha, 1.5f); }
    DrawLoopGeometry(dynEdgeGeo.Get(), false, dynEdgeAlpha, 1.5f);

    // ---- Markers: distance is position (near = just outside the ring, far = the edge ellipse).
    const Vec2 halfExtent = size * (0.5 * kEdgeEllipseScale);
    const auto markerAnchor = [&](float bearing, float closeness)
    {
        const Vec2 inner = centre + (toScreen(Project(RingPoint(bearing), view)) - centre) * kNearMarkerRadius;
        return Lerp(centre + EdgePoint(bearing, halfExtent), inner, closeness);
    };
    const Vec2 pillPad{4.0 * pixelScale, 1.0 * pixelScale};

    // Subtle neutral onset pulse for pending (unclassified direction-first) tracks, without icon or label.
    for (const Mark& mark : marks)
    {
        if (!mark.pending || mark.onsetAge >= kOnsetWaveSeconds) { continue; }
        const float t = mark.onsetAge / kOnsetWaveSeconds;
        const float travel = 1.0f - (1.0f - t) * (1.0f - t);
        arcScratch_.clear();
        for (int step = 0; step <= 8; ++step)
        {
            const float bearing = mark.az + Lerp(-10.0f, 10.0f, step / 8.0f);
            arcScratch_.push_back(Lerp(markerAnchor(bearing, 0.35f), toScreen(Project(RingPoint(bearing), view)), travel));
        }
        const Rgba pulse{0.85f, 0.95f, 1.0f, mark.alpha * 0.55f * (1.0f - t) * std::min(1.0f, t * 8.0f)};
        Polyline(arcScratch_, Lerp(5.0f, 2.0f, t) * pixelScale, pulse);
    }

    struct Marker
    {
        const Mark* mark;
        float pixels;
        Rgba color;
        float closeness;
        std::wstring name, distance;
        Vec2 nameSize{}, distanceSize{};
        ComPtr<IDWriteTextLayout> nameLayout, distanceLayout;
    };
    std::vector<Marker> markers;
    layoutScratch_.clear();
    for (const Mark& mark : marks)
    {
        if (!mark.marker || mark.pending) { continue; }
        // No distance: halfway between the near circle and the edge ellipse.
        const float closeness = mark.distM ? Nearness(*mark.distM, kFarDistanceMeters) : 0.5f;
        const float threat = ThreatOf(mark);
        const float pixels = kIconSize * pixelScale * Lerp(0.85f, 1.25f, threat) * Lerp(0.9f, 1.1f, closeness) * Lerp(0.75f, 1.0f, mark.alpha);
        // Opaque while new to catch the eye, then see-through so it never hides an opponent.
        const float settled = SmoothStep(kOnsetWaveSeconds, kOnsetWaveSeconds + 0.5f, mark.onsetAge);
        const Rgba color = WithAlpha(StyledColorOf(mark, params.palette), mark.alpha * Lerp(1.0f, kIconOpacity, settled));
        std::wstring distance = mark.distM ? std::to_wstring(static_cast<int>(std::lround(*mark.distM))) + L"m" : L"?m";
        if (mark.distM && mark.elevM && std::fabs(*mark.elevM) >= kVerticalThresholdMeters)
        {
            distance = std::to_wstring(static_cast<int>(std::lround(HorizontalMeters(mark)))) + L"m " +
                (*mark.elevM > 0.0f ? L"↑" : L"↓") + std::to_wstring(static_cast<int>(std::lround(std::fabs(*mark.elevM)))) + L"m";
        }
        else if (mark.muffled >= 0.5f)
        {
            distance += L" (Muffled)";
        }
        MarkerLayout item;
        item.anchor = markerAnchor(mark.az, closeness);
        item.iconRadius = 0.84f * pixels;
        const std::wstring name = mark.stage == EventStage::Direction || mark.cls == "Unknown" ? L"Sound" : DisplayName(mark.cls);
        Marker marker{&mark, pixels, color, closeness, name, distance};
        if (params.labels && small_ && number_)
        {
            marker.nameLayout = MakeTextLayout(marker.name, small_.Get(), marker.nameSize);
            marker.distanceLayout = MakeTextLayout(marker.distance, number_.Get(), marker.distanceSize);
            item.labelSize = Vec2{std::max(marker.nameSize.x, marker.distanceSize.x),
                marker.nameSize.y + marker.distanceSize.y} + pillPad * 2.0;
        }
        markers.push_back(std::move(marker));
        layoutScratch_.push_back(item);
    }
    LayoutMarkers(layoutScratch_);

    for (size_t i = 0; i < markers.size(); ++i)
    {
        const Marker& marker = markers[i];
        const Mark& mark = *marker.mark;
        const MarkerLayout& item = layoutScratch_[i];
        const Vec2 pos = item.iconPos;
        const float p = marker.pixels;
        const float a = marker.color.a;

        // Onset wave: once, a short arc runs from the icon in to the ring and shrinks.
        if (mark.onsetAge < kOnsetWaveSeconds)
        {
            const float t = mark.onsetAge / kOnsetWaveSeconds;
            const float travel = 1.0f - (1.0f - t) * (1.0f - t);
            arcScratch_.clear();
            for (int step = 0; step <= 8; ++step)
            {
                const float bearing = mark.az + Lerp(-12.0f, 12.0f, step / 8.0f);
                arcScratch_.push_back(Lerp(markerAnchor(bearing, marker.closeness), toScreen(Project(RingPoint(bearing), view)), travel));
            }
            const Rgba wave = WithAlpha(marker.color, a * (1.0f - t) * std::min(1.0f, t * 8.0f));
            Polyline(arcScratch_, Lerp(7.0f, 3.0f, t) * pixelScale + 2.0f, Rgba{0, 0, 0, 0.4f * wave.a});
            Polyline(arcScratch_, Lerp(7.0f, 3.0f, t) * pixelScale, wave);
        }
        if (Length(pos - item.anchor) > 3.0)
        {
            // Nudged off another marker: a dot at the true bearing and a thin line to the icon.
            const Rgba leader = WithAlpha(marker.color, 0.8f * a);
            Line(item.anchor, pos, 2.0f, leader, true);
            Disc(item.anchor, 3.0f * pixelScale, leader);
        }
        // Black line-art icons sit on a saturated class-colour disc with a dark outline.
        Disc(pos, 0.84f * p, Rgba{0, 0, 0, 0.75f * a});
        Disc(pos, 0.78f * p, marker.color);
        Disc(pos, 0.68f * p, WithAlpha(Lerp(marker.color, Rgba{1, 1, 1, 1}, 0.25f), a));

        const Rgba glyph{0.05f, 0.06f, 0.09f, a};
        const wchar_t* icon = IconFor(mark.cls, params.vehicleIcon);
        const auto bitmap = icon ? icons_.find(icon) : icons_.end();
        if (icon && std::wstring(icon) == L"!")
        {
            Rect(pos + Vec2{-0.07, -0.38} * p, pos + Vec2{0.07, 0.12} * p, glyph);
            Disc(pos + Vec2{0.0, 0.28} * p, 0.08f * p, glyph);
        }
        else if (bitmap != icons_.end())
        {
            const float h = 0.5f * p;
            rt_->DrawBitmap(bitmap->second.Get(), D2D1::RectF(static_cast<float>(pos.x) - h, static_cast<float>(pos.y) - h,
                static_cast<float>(pos.x) + h, static_cast<float>(pos.y) + h), a, D2D1_BITMAP_INTERPOLATION_MODE_LINEAR);
        }
        else
        {
            // Speaker-style wave: a dot and three arcs opening to the right.
            const Vec2 origin = pos - Vec2{0.3 * p, 0.0};
            Disc(origin, 0.08f * p, glyph);
            for (const float r : {0.25f, 0.45f, 0.65f}) { Arc(origin, r * p, -0.8f, 0.8f, 0.09f * p, glyph); }
        }

        if (params.labels && marker.nameLayout && marker.distanceLayout)
        {
            const float textAlpha = SmoothStep(0.45f, 0.85f, mark.alpha);
            const Vec2 topLeft = item.labelTopLeft;
            Rect(topLeft, topLeft + item.labelSize, Rgba{0.02f, 0.03f, 0.05f, 0.7f * textAlpha});
            const double middleX = topLeft.x + 0.5 * item.labelSize.x;
            DrawTextLayout(Vec2{middleX - 0.5 * marker.nameSize.x, topLeft.y + pillPad.y},
                marker.nameLayout.Get(), 0.85f * textAlpha);
            DrawTextLayout(Vec2{middleX - 0.5 * marker.distanceSize.x, topLeft.y + pillPad.y + marker.nameSize.y},
                marker.distanceLayout.Get(), textAlpha);
        }
    }
    if (params.labels && staticCache_.hasLabels)
    {
        for (const StaticRangeLabel& rl : staticCache_.labels)
        {
            if (!rl.layout) { continue; }
            const Vec2 topLeft = rl.at + Vec2{-0.5 * rl.size.x, 3.0};
            Rect(topLeft - pillPad, topLeft + rl.size + pillPad, Rgba{0.02f, 0.03f, 0.05f, 0.45f});
            DrawTextLayout(topLeft, rl.layout.Get(), 0.9f);
        }
    }
}
}
