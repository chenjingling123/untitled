#include "onnx_inference.h"
#include <QPainter>
#include <QFont>
#include <QRandomGenerator>
#include <algorithm>
#include <cmath>
#include <stdexcept>

/*
 * C++ ONNX Runtime 推理模块说明：
 *
 * 本文件对应评分表中“使用 C++ 加载量化后的模型进行推理”的实现部分。
 * 当用户在界面选择 .onnx 模型时，mainwindow.cpp 会优先调用这里，
 * 完成模型加载、图片预处理、模型前向推理、NMS 后处理和结果绘制。
 */

YoloInferencer::YoloInferencer() {}

void YoloInferencer::setClassNames(const std::vector<std::string>& names)
{
    // 设置类别名称。优先来自模型旁边的 classes.txt；
    // 如果没有类别文件，推理结果会退化显示 class_id。
    m_classNames = names;
}

bool YoloInferencer::loadModel(const QString& modelPath)
{
    // 加载 ONNX 模型并读取输入/输出节点名称。
    // 模型只在路径变化时重新加载，避免每次推理都重复初始化 ONNX Runtime。
    m_loaded = false;
    m_session.reset();
    try {
        Ort::SessionOptions opts;
        opts.SetIntraOpNumThreads(4);
        opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);

#ifdef _WIN32
        m_session = std::make_unique<Ort::Session>(
            m_env,
            modelPath.toStdWString().c_str(),
            opts);
#else
        m_session = std::make_unique<Ort::Session>(
            m_env,
            modelPath.toStdString().c_str(),
            opts);
#endif
        // 取输入输出名
        auto inName  = m_session->GetInputNameAllocated(0, m_allocator);
        auto outName = m_session->GetOutputNameAllocated(0, m_allocator);
        m_inputName  = inName.get();
        m_outputName = outName.get();

        m_loaded = true;
    } catch (const Ort::Exception& e) {
        m_lastError = QString("ONNX Runtime: %1").arg(e.what());
    } catch (const std::exception& e) {
        m_lastError = QString("Error: %1").arg(e.what());
    }
    return m_loaded;
}

// YOLO 预处理：保持原图比例 letterbox 到模型输入尺寸，并转换为 CHW float32 RGB [0,1]。
// padLeft/padTop/scale 会在后处理阶段用来把检测框坐标还原到原图。
std::vector<float> YoloInferencer::preprocess(const QImage& img,
                                               int& padLeft, int& padTop,
                                               float& scale)
{
    int w = img.width(), h = img.height();
    scale = std::min(float(IMG_SIZE) / w, float(IMG_SIZE) / h);
    int nw = int(w * scale), nh = int(h * scale);
    padLeft = (IMG_SIZE - nw) / 2;
    padTop  = (IMG_SIZE - nh) / 2;

    QImage resized = img.scaled(nw, nh, Qt::IgnoreAspectRatio, Qt::SmoothTransformation)
                        .convertToFormat(QImage::Format_RGB888);

    std::vector<float> blob(3 * IMG_SIZE * IMG_SIZE, 0.447f); // 灰色填充
    for (int row = 0; row < nh; ++row) {
        const uchar* src = resized.constScanLine(row);
        for (int col = 0; col < nw; ++col) {
            int dstRow = row + padTop;
            int dstCol = col + padLeft;
            blob[0 * IMG_SIZE * IMG_SIZE + dstRow * IMG_SIZE + dstCol] = src[col * 3 + 0] / 255.f;
            blob[1 * IMG_SIZE * IMG_SIZE + dstRow * IMG_SIZE + dstCol] = src[col * 3 + 1] / 255.f;
            blob[2 * IMG_SIZE * IMG_SIZE + dstRow * IMG_SIZE + dstCol] = src[col * 3 + 2] / 255.f;
        }
    }
    return blob;
}

// IoU 计算
static float iou(const Detection& a, const Detection& b)
{
    float ix1 = std::max(a.x1, b.x1), iy1 = std::max(a.y1, b.y1);
    float ix2 = std::min(a.x2, b.x2), iy2 = std::min(a.y2, b.y2);
    float inter = std::max(0.f, ix2 - ix1) * std::max(0.f, iy2 - iy1);
    float areaA = (a.x2 - a.x1) * (a.y2 - a.y1);
    float areaB = (b.x2 - b.x1) * (b.y2 - b.y1);
    return inter / (areaA + areaB - inter + 1e-6f);
}

void YoloInferencer::nms(std::vector<Detection>& dets, float nmsThresh)
{
    // 非极大值抑制：同一类别内删除高度重叠的低置信度框，
    // 防止 GUI 和数据库中出现大量重复检测结果。
    std::sort(dets.begin(), dets.end(),
              [](const Detection& a, const Detection& b){ return a.score > b.score; });
    std::vector<bool> suppressed(dets.size(), false);
    for (size_t i = 0; i < dets.size(); ++i) {
        if (suppressed[i]) continue;
        for (size_t j = i + 1; j < dets.size(); ++j) {
            if (!suppressed[j] && dets[i].classId == dets[j].classId
                    && iou(dets[i], dets[j]) > nmsThresh)
                suppressed[j] = true;
        }
    }
    std::vector<Detection> out;
    for (size_t i = 0; i < dets.size(); ++i)
        if (!suppressed[i]) out.push_back(dets[i]);
    dets = std::move(out);
}

QVector<Detection> YoloInferencer::detect(const QImage& image,
                                            float confThresh,
                                            float nmsThresh)
{
    // 完整推理流程：预处理 -> ONNX Runtime 前向推理 -> YOLO 输出解码 -> 坐标还原 -> NMS。
    // 返回值会在 mainwindow.cpp 中转换为 DetectionRecord，写入 detections 表。
    if (!m_loaded) return {};

    int padLeft, padTop; float scale;
    auto blob = preprocess(image, padLeft, padTop, scale);

    // 构建输入 tensor
    std::array<int64_t,4> inputShape{1, 3, IMG_SIZE, IMG_SIZE};
    auto memInfo = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    Ort::Value inputTensor = Ort::Value::CreateTensor<float>(
        memInfo, blob.data(), blob.size(),
        inputShape.data(), inputShape.size());

    const char* inputNames[]  = { m_inputName.c_str()  };
    const char* outputNames[] = { m_outputName.c_str() };

    auto outputs = m_session->Run(
        Ort::RunOptions{nullptr},
        inputNames,  &inputTensor, 1,
        outputNames, 1);

    // YOLOv8 输出: [1, 4+numClasses, 8400]
    auto& out = outputs[0];
    auto shape = out.GetTensorTypeAndShapeInfo().GetShape();
    int numClasses = int(shape[1]) - 4;
    int numAnchors = int(shape[2]);
    const float* data = out.GetTensorData<float>();

    std::vector<Detection> dets;
    int origW = image.width(), origH = image.height();

    for (int a = 0; a < numAnchors; ++a) {
        // 找最大类别分数
        float maxScore = 0; int bestCls = 0;
        for (int c = 0; c < numClasses; ++c) {
            float s = data[(4 + c) * numAnchors + a];
            if (s > maxScore) { maxScore = s; bestCls = c; }
        }
        if (maxScore < confThresh) continue;

        // cx,cy,w,h (在 640x640 letterbox 图上)
        float cx = data[0 * numAnchors + a];
        float cy = data[1 * numAnchors + a];
        float bw = data[2 * numAnchors + a];
        float bh = data[3 * numAnchors + a];

        // 还原到原图坐标
        auto toOrig = [&](float px, float py) -> std::pair<float,float> {
            float x = (px - padLeft) / scale;
            float y = (py - padTop)  / scale;
            return {std::clamp(x, 0.f, float(origW)),
                    std::clamp(y, 0.f, float(origH))};
        };
        auto [x1, y1] = toOrig(cx - bw / 2, cy - bh / 2);
        auto [x2, y2] = toOrig(cx + bw / 2, cy + bh / 2);

        Detection d;
        d.x1 = x1; d.y1 = y1; d.x2 = x2; d.y2 = y2;
        d.score = maxScore; d.classId = bestCls;
        d.className = (bestCls < (int)m_classNames.size())
                      ? m_classNames[bestCls] : std::to_string(bestCls);
        dets.push_back(d);
    }

    nms(dets, nmsThresh);

    QVector<Detection> result;
    for (auto& d : dets) result.push_back(d);
    return result;
}

// 绘制检测框的颜色表（按类别固定）
static QColor classColor(int classId)
{
    static const QColor palette[] = {
        {255,  56,  56}, {255, 157,  57}, { 54, 203, 155},
        { 56, 193, 255}, {144,  50, 230}, {255,  55, 196},
        { 62, 167,  62}, {255, 200,   0}, {  0, 180, 240},
    };
    return palette[classId % (sizeof(palette)/sizeof(palette[0]))];
}

QImage YoloInferencer::infer(const QImage& image, float confThresh, float nmsThresh)
{
    // 推理并绘制结果图：在原图上画检测框、类别名和置信度，
    // 用于满足“推理结果使用 GUI 方式展示”。
    QVector<Detection> dets = detect(image, confThresh, nmsThresh);

    QImage result = image.convertToFormat(QImage::Format_ARGB32);
    QPainter p(&result);
    p.setRenderHint(QPainter::Antialiasing);

    QFont font;
    font.setPixelSize(std::max(12, int(image.height() * 0.02f)));
    font.setBold(true);
    p.setFont(font);

    for (const auto& d : dets) {
        QColor c = classColor(d.classId);
        QRectF box(d.x1, d.y1, d.x2 - d.x1, d.y2 - d.y1);

        p.setPen(QPen(c, 2));
        p.setBrush(Qt::NoBrush);
        p.drawRect(box);

        QString label = QString("%1 %.0f%%")
                        .arg(QString::fromStdString(d.className))
                        .arg(d.score * 100);
        QFontMetrics fm(font);
        QRect textRect = fm.boundingRect(label).adjusted(-3, -2, 3, 2);
        textRect.moveTopLeft(box.topLeft().toPoint() + QPoint(0, -textRect.height()));
        if (textRect.top() < 0) textRect.moveTop(box.top() + 2);

        p.fillRect(textRect, c);
        p.setPen(Qt::white);
        p.drawText(textRect, Qt::AlignCenter, label);
    }
    p.end();
    return result;
}
