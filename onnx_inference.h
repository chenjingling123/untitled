#pragma once
#include <QString>
#include <QImage>
#include <QVector>
#include <vector>
#include <string>
#include <memory>

// MinGW 没有 MSVC SAL 注解，提前定义为空防止编译报错
#if defined(__GNUC__) && !defined(_MSC_VER)
#  ifndef _Frees_ptr_opt_
#    define _Frees_ptr_opt_
#  endif
#  ifndef _In_
#    define _In_
#  endif
#  ifndef _Out_
#    define _Out_
#  endif
#  ifndef _Inout_
#    define _Inout_
#  endif
#  ifndef _In_opt_
#    define _In_opt_
#  endif
#  ifndef _Out_opt_
#    define _Out_opt_
#  endif
#  ifndef _Outptr_
#    define _Outptr_
#  endif
#  ifndef _Outptr_opt_
#    define _Outptr_opt_
#  endif
#  ifndef _Outptr_opt_result_maybenull_
#    define _Outptr_opt_result_maybenull_
#  endif
#  ifndef _In_reads_
#    define _In_reads_(x)
#  endif
#  ifndef _In_reads_opt_
#    define _In_reads_opt_(x)
#  endif
#  ifndef _Out_writes_
#    define _Out_writes_(x)
#  endif
#  ifndef _Out_writes_opt_
#    define _Out_writes_opt_(x)
#  endif
#  ifndef _Inout_updates_all_
#    define _Inout_updates_all_(x)
#  endif
#  ifndef _Outptr_result_buffer_maybenull_
#    define _Outptr_result_buffer_maybenull_(x)
#  endif
#  ifndef _Check_return_
#    define _Check_return_
#  endif
#  ifndef _Ret_maybenull_
#    define _Ret_maybenull_
#  endif
#  ifndef _Ret_notnull_
#    define _Ret_notnull_
#  endif
#  ifndef _Null_terminated_
#    define _Null_terminated_
#  endif
#  ifndef _Maybenull_
#    define _Maybenull_
#  endif
#  ifndef _Notnull_
#    define _Notnull_
#  endif
#  ifndef _Pre_satisfies_
#    define _Pre_satisfies_(x)
#  endif
#  ifndef _Field_size_
#    define _Field_size_(x)
#  endif
#  ifndef _Field_size_opt_
#    define _Field_size_opt_(x)
#  endif
#  ifndef _Field_z_
#    define _Field_z_
#  endif
#  ifndef _Frees_ptr_
#    define _Frees_ptr_
#  endif
#endif

#include <onnxruntime_cxx_api.h>

struct Detection {
    float x1, y1, x2, y2;
    float score;
    int   classId;
    std::string className;
};

class YoloInferencer {
public:
    explicit YoloInferencer();
    ~YoloInferencer() = default;

    void setClassNames(const std::vector<std::string>& names);

    bool loadModel(const QString& modelPath);
    bool isLoaded() const { return m_loaded; }
    QString lastError() const { return m_lastError; }

    // 返回绘制了检测框的结果图
    QImage infer(const QImage& image,
                 float confThresh = 0.25f,
                 float nmsThresh  = 0.45f);

    QVector<Detection> detect(const QImage& image,
                               float confThresh,
                               float nmsThresh);

private:
    std::vector<float> preprocess(const QImage& img,
                                  int& padLeft, int& padTop,
                                  float& scale);
    void nms(std::vector<Detection>& dets, float nmsThresh);

    Ort::Env                     m_env{ORT_LOGGING_LEVEL_WARNING, "yolo"};
    std::unique_ptr<Ort::Session> m_session;
    Ort::AllocatorWithDefaultOptions m_allocator;
    std::string m_inputName;
    std::string m_outputName;
    std::vector<std::string> m_classNames;
    QString m_lastError;
    bool    m_loaded = false;

    static constexpr int IMG_SIZE = 640;
};
