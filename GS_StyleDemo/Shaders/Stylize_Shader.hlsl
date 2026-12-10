// ============================================================================
// 3DGS 实时多风格化后处理核心着色器 (UE5 Post Process Material Custom Node)
// 适用管线: XGrids LCC4Unreal (LCC2 深度缓冲 + PostProcessInput0)
//
// Custom 节点配置:
//   Output Type: CMOT Float 3
//   Inputs (严格区分大小写):
//     1. BaseColor     <- SceneTexture: PostProcessInput0 (Color)
//     2. BaseDepth     <- SceneTexture: SceneDepth (Color)
//     3. TexelSize     <- SceneTexture: PostProcessInput0 (InvSize)
//     4. StyleID       <- MPC_Stylize: StyleID (0=写实, 1=水墨, 2=赛博霓虹, 3=素描, 4=油画)
//     5. BlendWeight   <- MPC_Stylize: BlendWeight (0.0 ~ 1.0 平滑过渡)
//     6. EdgeStrength  <- MPC_Stylize: EdgeStrength (默认 1.0)
// ============================================================================

float2 uvC = GetDefaultSceneTextureUV(Parameters, 14);
float2 uvD = GetDefaultSceneTextureUV(Parameters, 1);
float2 px  = TexelSize;

// --- 1. 深度 + 色彩双通道 Sobel 边缘检测 (核心几何与纹理轮廓提取) ---
float3 cTL = SceneTextureLookup(uvC + float2(-px.x, -px.y), 14, false).rgb;
float3 cT  = SceneTextureLookup(uvC + float2( 0.0,  -px.y), 14, false).rgb;
float3 cTR = SceneTextureLookup(uvC + float2( px.x, -px.y), 14, false).rgb;
float3 cL  = SceneTextureLookup(uvC + float2(-px.x,  0.0 ), 14, false).rgb;
float3 cR  = SceneTextureLookup(uvC + float2( px.x,  0.0 ), 14, false).rgb;
float3 cBL = SceneTextureLookup(uvC + float2(-px.x,  px.y), 14, false).rgb;
float3 cB  = SceneTextureLookup(uvC + float2( 0.0,   px.y), 14, false).rgb;
float3 cBR = SceneTextureLookup(uvC + float2( px.x,  px.y), 14, false).rgb;

float3 gxC = -cTL - 2.0 * cL - cBL + cTR + 2.0 * cR + cBR;
float3 gyC = -cTL - 2.0 * cT - cTR + cBL + 2.0 * cB + cBR;
float colorEdge = length(gxC) + length(gyC);

// 深度边缘（归一化抗距离衰减）
float dCenter = max(BaseDepth, 1.0);
float dL = SceneTextureLookup(uvD + float2(-px.x, 0.0), 1, false).r;
float dR = SceneTextureLookup(uvD + float2( px.x, 0.0), 1, false).r;
float dT = SceneTextureLookup(uvD + float2( 0.0, -px.y), 1, false).r;
float dB = SceneTextureLookup(uvD + float2( 0.0,  px.y), 1, false).r;
float depthEdge = (abs(dL - dR) + abs(dT - dB)) / (dCenter * 0.08 + 1.0);

float edge = saturate((colorEdge * 0.45 + depthEdge * 1.2) * EdgeStrength);
float luma = dot(BaseColor, float3(0.299, 0.587, 0.114));
float3 styled = BaseColor;
int mode = (int)round(StyleID);

// --- 2. 风格 1: 东方水墨国画 (Ink Wash Painting) ---
if (mode == 1)
{
    // 宣纸底色 + 墨韵层次量化 + 深度雾效留白
    float3 paperColor = float3(0.94, 0.91, 0.85);
    float3 inkColor   = float3(0.08, 0.09, 0.11);
    float inkTone = floor(saturate(luma * 1.15) * 5.0) / 5.0;
    inkTone = lerp(luma, inkTone, 0.55);
    float3 wash = lerp(inkColor, paperColor, saturate(inkTone + 0.08));
    // 保留极淡的青绿/赭石设色
    float3 mutedColor = lerp(float3(luma, luma, luma), BaseColor, 0.22);
    wash = lerp(wash, wash * (mutedColor + 0.55), 0.35);
    // 浓墨勾边 + 远景水墨留白
    float inkLine = smoothstep(0.22, 0.68, edge);
    float depthFog = saturate((BaseDepth - 600.0) / 2500.0);
    styled = lerp(wash, inkColor, inkLine * 0.85);
    styled = lerp(styled, paperColor, depthFog * 0.55);
}
// --- 3. 风格 2: 赛博朋克霓虹 (Cyberpunk Neon) ---
else if (mode == 2)
{
    // 暗部压深偏蓝紫 + 亮部青/品红双色霓虹映射 + 发光轮廓线
    float3 darkBase = BaseColor * float3(0.25, 0.18, 0.42);
    float3 neonCyan    = float3(0.05, 0.95, 1.00);
    float3 neonMagenta = float3(1.00, 0.10, 0.65);
    float3 neonGrad = lerp(neonCyan, neonMagenta, smoothstep(0.15, 0.85, luma));
    float glowLine = smoothstep(0.18, 0.65, edge);
    styled = darkBase + neonGrad * glowLine * 1.6 + neonGrad * pow(saturate(luma), 2.2) * 0.55;
}
// --- 4. 风格 3: 手绘素描 (Architectural Sketch) ---
else if (mode == 3)
{
    // 素描纸纹理 + 交叉排线模拟 + 铅笔轮廓
    float2 pixCoord = uvC / max(px, float2(1e-5, 1e-5));
    float hatch1 = step(0.5, frac((pixCoord.x + pixCoord.y) * 0.12));
    float hatch2 = step(0.5, frac((pixCoord.x - pixCoord.y) * 0.12));
    float shade = 1.0;
    if (luma < 0.65) shade -= (1.0 - hatch1) * 0.28;
    if (luma < 0.38) shade -= (1.0 - hatch2) * 0.35;
    if (luma < 0.18) shade -= 0.25;
    float pencilEdge = smoothstep(0.16, 0.55, edge);
    float3 paper = float3(0.95, 0.94, 0.91);
    float3 graphite = float3(0.14, 0.14, 0.16);
    styled = lerp(graphite, paper, saturate(shade * (1.0 - pencilEdge * 0.88)));
}
// --- 5. 风格 4: 印象派油画 (Lightweight Kuwahara-like Oil Paint) ---
else if (mode == 4)
{
    // 轻量 4 象限最小方差平滑（在 RTX 3060 上极低开销实现油画笔触）
    float3 m0 = (cTL + cT + cL + BaseColor) * 0.25;
    float3 m1 = (cT + cTR + BaseColor + cR) * 0.25;
    float3 m2 = (cL + BaseColor + cBL + cB) * 0.25;
    float3 m3 = (BaseColor + cR + cB + cBR) * 0.25;

    float v0 = dot(cTL - m0, cTL - m0) + dot(cT - m0, cT - m0) + dot(cL - m0, cL - m0) + dot(BaseColor - m0, BaseColor - m0);
    float v1 = dot(cT - m1, cT - m1) + dot(cTR - m1, cTR - m1) + dot(BaseColor - m1, BaseColor - m1) + dot(cR - m1, cR - m1);
    float v2 = dot(cL - m2, cL - m2) + dot(BaseColor - m2, BaseColor - m2) + dot(cBL - m2, cBL - m2) + dot(cB - m2, cB - m2);
    float v3 = dot(BaseColor - m3, BaseColor - m3) + dot(cR - m3, cR - m3) + dot(cB - m3, cB - m3) + dot(cBR - m3, cBR - m3);

    float3 paint = m0;
    float minV = v0;
    if (v1 < minV) { minV = v1; paint = m1; }
    if (v2 < minV) { minV = v2; paint = m2; }
    if (v3 < minV) { minV = v3; paint = m3; }

    // 色彩饱和度增强 + 轻微色阶化
    float pLuma = dot(paint, float3(0.299, 0.587, 0.114));
    paint = lerp(float3(pLuma, pLuma, pLuma), paint, 1.38);
    paint = floor(saturate(paint) * 10.0 + 0.5) / 10.0;
    styled = paint * (1.0 - smoothstep(0.35, 0.85, edge) * 0.25);
}

// --- 6. 与原图平滑插值过渡 (BlendWeight: 0=原图, 1=完全风格化) ---
return lerp(BaseColor, saturate(styled), saturate(BlendWeight));
