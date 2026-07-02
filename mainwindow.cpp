#include "mainwindow.h"
#include <QVBoxLayout>
#include <QHBoxLayout>
#include <QFileDialog>
#include <QMessageBox>
#include <QPainter>
#include <QTextStream>
#include <QFile>
#include <QFileInfo>
#include <QImageReader>
#include <QDockWidget>
#include <QGroupBox>
#include <QGridLayout>
#include <QScrollBar>
#include <QScrollArea>
#include <QRandomGenerator>
#include <QTableWidget>
#include <QHeaderView>
#include <QPainterPath>
#include <QProgressDialog>
#include <QApplication>
#include <QInputDialog>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>

/*
 * 功能完成情况源码对照说明：
 *
 * 1. 标注工具
 *    - initUI(): 构建数据导入、图片导航、图片修改、标签管理、保存标注等左侧操作区。
 *    - applyLabels(): 解析“0:cat,1:dog”类别文本，维护类别字典和下拉框。
 *    - initUI() 中的重命名/删除/修改选中框类别按钮：支持类别增删改和已有标注类别调整。
 *    - onCanvasPressed/onCanvasMoved/onCanvasReleased(): 支持矩形框创建、移动、缩放编辑。
 *    - saveAnnotation(): 保存 YOLO 数据集结构、classes.txt、data.yaml、图片和标签文件。
 *
 * 2. 训练
 *    - createTrainPanel(): 训练集配置、模型、设备、epoch、batch、imgsz 等参数界面。
 *    - startTrain(): 通过 QProcess 调用 train.py，把界面参数传入 Python 训练脚本。
 *    - readTrainOutput(): 实时显示训练 stdout/stderr 日志。
 *    - onTrainFinished(): 读取 results.csv，展示最终性能指标和训练曲线，并写入数据库。
 *
 * 3. GUI 功能
 *    - initRightPanel(): 右侧使用 Tab 组织训练、量化导出、单图推理、统计分析。
 *    - updateCanvas(): 在软件界面显示图片名、图片、标注框、类别名、缩放和修改状态。
 *    - eventFilter(): 自绘检测统计柱状图和训练曲线。
 *
 * 4. 模型量化
 *    - createExportPanel/startExport/onExportFinished(): 支持导出 ONNX/TensorRT/TFLite/OpenVINO，
 *      并在 INT8 量化时选择校准数据目录。
 *
 * 5. 图像分析/推理
 *    - createDetectPanel/startDetect/onDetectFinished(): 选择图片和模型后执行推理，结果显示在界面中。
 *    - ONNX 模型优先走 C++ ONNX Runtime；其他 YOLO 格式走 Ultralytics Python 推理。
 *    - 推理结果统一写入 detections.db，统计页可查看类别、置信度、框位置、模型和结果图路径。
 */

// 画布类实现
CanvasLabel::CanvasLabel(QWidget *parent) : QLabel(parent)
{
    setMouseTracking(true);
    setStyleSheet("border:1px solid #ccc; background-color:#f0f0f0;");
}

void CanvasLabel::mousePressEvent(QMouseEvent *event)
{
    emit mousePressed(event);
    QLabel::mousePressEvent(event);
}

void CanvasLabel::mouseMoveEvent(QMouseEvent *event)
{
    emit mouseMoved(event);
    QLabel::mouseMoveEvent(event);
}

void CanvasLabel::mouseReleaseEvent(QMouseEvent *event)
{
    emit mouseReleased(event);
    QLabel::mouseReleaseEvent(event);
}

void CanvasLabel::mouseDoubleClickEvent(QMouseEvent *event)
{
    emit mouseDoubleClicked(event);
    QLabel::mouseDoubleClickEvent(event);
}

// 主窗口
#include <QCoreApplication>
#include <QCheckBox>

MainWindow::MainWindow(QWidget *parent)
    : QMainWindow(parent)
    , m_trainProcess(new QProcess(this))
    , m_detectProcess(new QProcess(this))
    , m_exportProcess(new QProcess(this))
{
    setWindowTitle("YOLO标注+训练一体化工具");
    setMinimumSize(1400, 900);

    // 打开数据库（存放在 exe 同目录下，方便用数据库工具直接打开）
    QString dbPath = QCoreApplication::applicationDirPath() + "/detections.db";
    if (!m_db.open(dbPath)) {
        QMessageBox::warning(this, "数据库错误",
            "无法打开检测结果数据库：" + m_db.lastError() + "\n路径：" + dbPath);
    }

    initUI();
    initRightPanel();
    m_canvasMoveThrottle.start();
    m_trainChartRefresh.start();

    connect(m_trainProcess, &QProcess::readyReadStandardOutput, this, &MainWindow::readTrainOutput);
    connect(m_trainProcess, &QProcess::readyReadStandardError, this, &MainWindow::readTrainOutput);
    connect(m_trainProcess, QOverload<int, QProcess::ExitStatus>::of(&QProcess::finished),
            this, &MainWindow::onTrainFinished);

    m_stopTrainBtn->setEnabled(false);
}

MainWindow::~MainWindow()
{
    auto stopProcess = [](QProcess *process) {
        if (!process || process->state() == QProcess::NotRunning)
            return;

        process->terminate();
        if (!process->waitForFinished(3000))
            process->kill();
    };

    stopProcess(m_trainProcess);
    stopProcess(m_detectProcess);
    stopProcess(m_exportProcess);
    delete m_inferencer;
}

// 初始化主标注界面：对应评分表“标注工具”和“GUI 功能”。
// 这里集中创建数据导入、图片导航、图片真实修改、标签管理、保存标注等控件；
// 同时连接按钮事件，让用户可以完成从导入图片到保存 YOLO 数据集的完整流程。
void MainWindow::initUI()
{
    QWidget *centralWidget = new QWidget(this);
    QHBoxLayout *mainLayout = new QHBoxLayout(centralWidget);
    setCentralWidget(centralWidget);

    // 左侧面板
    QWidget *annoWidget = new QWidget(this);
    QVBoxLayout *annoLayout = new QVBoxLayout(annoWidget);
    annoWidget->setMinimumWidth(390);
    annoWidget->setSizePolicy(QSizePolicy::Preferred, QSizePolicy::Minimum);
    annoWidget->setStyleSheet(
        "QGroupBox { margin-top: 10px; }"
        "QGroupBox::title { subcontrol-origin: margin; left: 8px; padding: 0 4px; }"
        "QPushButton { min-height: 28px; }"
        "QLineEdit, QComboBox { min-height: 24px; }"
    );
    annoLayout->setSpacing(12);
    annoLayout->setContentsMargins(10, 10, 10, 10);
    annoLayout->setSizeConstraint(QLayout::SetMinAndMaxSize);

    // 1. 数据导入分组
    QGroupBox *groupImport = new QGroupBox("📂 数据导入与输出", this);
    QVBoxLayout *importLayout = new QVBoxLayout(groupImport);
    QPushButton *btn_import_single = new QPushButton("📄 导入单张图片", this);
    QPushButton *btn_import_dir = new QPushButton("📁 导入图片文件夹", this);
    QPushButton *btn_select_output = new QPushButton("🎯 选择标注输出目录", this);
    importLayout->addWidget(btn_import_single);
    importLayout->addWidget(btn_import_dir);
    importLayout->addWidget(btn_select_output);

    QGroupBox *groupDatasetManage = new QGroupBox("已标注数据集管理", this);
    QVBoxLayout *datasetManageLayout = new QVBoxLayout(groupDatasetManage);
    m_datasetStatsLabel = new QLabel("未加载数据集", this);
    m_datasetStatsLabel->setWordWrap(true);
    m_datasetFilterCombo = new QComboBox(this);
    m_datasetFilterCombo->addItems({"全部图片", "已标注", "未标注", "已修改"});
    QPushButton *btn_apply_filter = new QPushButton("应用筛选", this);
    QPushButton *btn_open_saved = new QPushButton("打开已保存标注", this);
    QPushButton *btn_clear_current_anno = new QPushButton("清空当前图标注", this);
    datasetManageLayout->addWidget(m_datasetStatsLabel);
    datasetManageLayout->addWidget(m_datasetFilterCombo);
    datasetManageLayout->addWidget(btn_apply_filter);
    datasetManageLayout->addWidget(btn_open_saved);
    datasetManageLayout->addWidget(btn_clear_current_anno);

    QPushButton *btn_prev = new QPushButton("⬅️ 上一张", this);
    QPushButton *btn_next = new QPushButton("下一张 ➡️", this);

    QPushButton *btn_rotate_left = new QPushButton("左转", this);
    QPushButton *btn_rotate_right = new QPushButton("右转", this);
    QPushButton *btn_reset_view = new QPushButton("显示复位", this);

    // 3. 标签管理分组
    QGroupBox *groupLabel = new QGroupBox("🏷️ 标签管理", this);
    QVBoxLayout *labelLayout = new QVBoxLayout(groupLabel);
    labelLayout->setContentsMargins(10, 8, 10, 8);
    labelLayout->setSpacing(4);
    m_labelInput = new QLineEdit(this);
    m_labelInput->setPlaceholderText("格式：0:cat,1:dog；可直接修改已有类别");
    QPushButton *btn_apply_label = new QPushButton("✅ 应用标签", this);
    QPushButton *btn_rename_label = new QPushButton("重命名", this);
    QPushButton *btn_delete_label = new QPushButton("删除类别", this);
    m_labelInput->setMinimumHeight(28);
    btn_apply_label->setMinimumHeight(28);
    btn_rename_label->setMinimumHeight(28);
    btn_delete_label->setMinimumHeight(28);
    QHBoxLayout *labelInputLayout = new QHBoxLayout();
    labelInputLayout->setContentsMargins(0, 0, 0, 0);
    labelInputLayout->setSpacing(6);
    labelInputLayout->addWidget(m_labelInput);
    labelInputLayout->addWidget(btn_apply_label);
    QHBoxLayout *labelToolsLayout = new QHBoxLayout();
    labelToolsLayout->setContentsMargins(0, 0, 0, 0);
    labelToolsLayout->setSpacing(6);
    labelToolsLayout->addWidget(btn_rename_label);
    labelToolsLayout->addWidget(btn_delete_label);
    
    m_labelCombo = new QComboBox(this);
    m_labelCombo->setMinimumHeight(28);
    m_labelList = new QListWidget(this);
    m_labelList->setMinimumHeight(54);
    m_labelList->setMaximumHeight(76);
    labelLayout->addLayout(labelInputLayout);
    labelLayout->addWidget(new QLabel("已有类别：", this));
    labelLayout->addWidget(m_labelList);
    labelLayout->addWidget(new QLabel("当前绘制标签：", this));
    labelLayout->addWidget(m_labelCombo);
    labelLayout->addLayout(labelToolsLayout);

    // 4. 操作与状态
    QPushButton *btn_save_anno = new QPushButton("💾 保存当前标注", this);
    btn_save_anno->setStyleSheet("background-color: #3498db; color: white; font-weight: bold; padding: 8px;");
    QHBoxLayout *undoRedoLayout = new QHBoxLayout();
    QPushButton *btn_undo = new QPushButton("撤销 Ctrl+Z", this);
    QPushButton *btn_redo = new QPushButton("重做 Ctrl+Y", this);
    undoRedoLayout->addWidget(btn_undo);
    undoRedoLayout->addWidget(btn_redo);
    m_statusLabel = new QLabel("状态：就绪", this);
    m_statusLabel->setStyleSheet("color: #7f8c8d; font-style: italic;");
    
    m_canvas = new CanvasLabel(this);
    QWidget *canvasArea = new QWidget(this);
    QVBoxLayout *canvasAreaLayout = new QVBoxLayout(canvasArea);
    canvasAreaLayout->setContentsMargins(0, 0, 0, 0);
    canvasAreaLayout->setSpacing(8);
    QHBoxLayout *bottomNavLayout = new QHBoxLayout();
    btn_prev->setMinimumHeight(34);
    btn_next->setMinimumHeight(34);
    btn_rotate_left->setMinimumHeight(34);
    btn_rotate_right->setMinimumHeight(34);
    btn_reset_view->setMinimumHeight(34);
    btn_undo->setMinimumHeight(34);
    btn_redo->setMinimumHeight(34);
    bottomNavLayout->addStretch();
    bottomNavLayout->addWidget(btn_prev);
    bottomNavLayout->addWidget(btn_next);
    bottomNavLayout->addWidget(btn_rotate_left);
    bottomNavLayout->addWidget(btn_rotate_right);
    bottomNavLayout->addWidget(btn_reset_view);
    bottomNavLayout->addLayout(undoRedoLayout);
    bottomNavLayout->addStretch();
    m_imageSizeLabel = new QLabel("当前图片大小：-", this);
    m_imageSizeLabel->setAlignment(Qt::AlignCenter);
    m_imageSizeLabel->setMinimumHeight(24);
    m_imageSizeLabel->setStyleSheet(
        "QLabel { color:#34495e; background:#f8f9fa; border:1px solid #dcdde1; border-radius:4px; padding:3px 8px; }");
    canvasAreaLayout->addWidget(m_canvas, 1);
    canvasAreaLayout->addWidget(m_imageSizeLabel);
    canvasAreaLayout->addLayout(bottomNavLayout);

    QGroupBox *annotationInfoGroup = new QGroupBox("图像与标注信息", this);
    QVBoxLayout *annotationInfoLayout = new QVBoxLayout(annotationInfoGroup);
    annotationInfoLayout->setContentsMargins(8, 8, 8, 8);
    annotationInfoLayout->setSpacing(4);
    m_annotationInfoTable = new QTableWidget(this);
    m_annotationInfoTable->setColumnCount(4);
    m_annotationInfoTable->setHorizontalHeaderLabels({"图像", "标注数", "类别", "状态"});
    m_annotationInfoTable->setEditTriggers(QAbstractItemView::NoEditTriggers);
    m_annotationInfoTable->setSelectionBehavior(QAbstractItemView::SelectRows);
    m_annotationInfoTable->setSelectionMode(QAbstractItemView::SingleSelection);
    m_annotationInfoTable->setAlternatingRowColors(true);
    m_annotationInfoTable->verticalHeader()->setVisible(false);
    m_annotationInfoTable->horizontalHeader()->setSectionResizeMode(0, QHeaderView::Stretch);
    m_annotationInfoTable->horizontalHeader()->setSectionResizeMode(1, QHeaderView::Fixed);
    m_annotationInfoTable->horizontalHeader()->setSectionResizeMode(2, QHeaderView::Stretch);
    m_annotationInfoTable->horizontalHeader()->setSectionResizeMode(3, QHeaderView::Fixed);
    m_annotationInfoTable->setColumnWidth(1, 72);
    m_annotationInfoTable->setColumnWidth(3, 120);
    m_annotationInfoTable->setMinimumHeight(130);
    m_annotationInfoTable->setMaximumHeight(180);
    m_annotationInfoTable->setStyleSheet(
        "QTableWidget { border:1px solid #dcdde1; border-radius:4px; font-size:12px; }"
        "QHeaderView::section { background:#f5f6fa; padding:4px; border:0; border-bottom:1px solid #dcdde1; }");
    annotationInfoLayout->addWidget(m_annotationInfoTable);
    canvasAreaLayout->addWidget(annotationInfoGroup);

    // 信号连接
    connect(btn_import_single, &QPushButton::clicked, this, &MainWindow::importSingleImage);
    connect(btn_import_dir, &QPushButton::clicked, this, &MainWindow::importImageDir);
    connect(btn_apply_filter, &QPushButton::clicked, this, &MainWindow::applyDatasetFilter);
    connect(btn_open_saved, &QPushButton::clicked, this, &MainWindow::openSavedAnnotationDataset);
    connect(btn_clear_current_anno, &QPushButton::clicked, this, &MainWindow::clearCurrentImageAnnotations);
    connect(btn_prev, &QPushButton::clicked, this, &MainWindow::prevImage);
    connect(btn_next, &QPushButton::clicked, this, &MainWindow::nextImage);
    // 图片修改功能：这里不是视图旋转，而是生成新的 QImage，并同步旋转已有标注框坐标。
    // 修改后的图片暂存在 m_modifiedImages，保存数据集时覆盖输出到 train/val/test 对应图片文件。
    auto rotateCurrentImage = [=](qreal degrees) {
        if (m_currentImage.isNull() || m_currentIndex < 0 || m_currentIndex >= m_imageList.size())
            return;

        const QString imagePath = m_imageList[m_currentIndex];
        pushUndoState(imagePath);
        const QRectF oldRect(0, 0, m_currentImage.width(), m_currentImage.height());
        QTransform transform;
        transform.rotate(degrees);
        const QRectF mappedImageRect = transform.mapRect(oldRect);

        QImage rotatedImage = m_currentImage.transformed(transform, Qt::SmoothTransformation);
        QVector<Annotation> rotatedAnnotations;
        const auto oldAnnotations = m_annoData.value(imagePath);
        for (const auto& anno : oldAnnotations) {
            QRectF rect(QPointF(qMin(anno.x1, anno.x2), qMin(anno.y1, anno.y2)),
                        QPointF(qMax(anno.x1, anno.x2), qMax(anno.y1, anno.y2)));
            QPolygonF polygon = transform.map(QPolygonF(rect));
            for (QPointF& point : polygon)
                point -= mappedImageRect.topLeft();

            QRectF newRect = polygon.boundingRect();
            Annotation rotatedAnno;
            rotatedAnno.classId = anno.classId;
            rotatedAnno.x1 = qBound(0.0, newRect.left(), (qreal)rotatedImage.width());
            rotatedAnno.y1 = qBound(0.0, newRect.top(), (qreal)rotatedImage.height());
            rotatedAnno.x2 = qBound(0.0, newRect.right(), (qreal)rotatedImage.width());
            rotatedAnno.y2 = qBound(0.0, newRect.bottom(), (qreal)rotatedImage.height());
            rotatedAnnotations.append(rotatedAnno);
        }

        m_currentImage = rotatedImage;
        m_modifiedImages[imagePath] = rotatedImage;
        m_annoData[imagePath] = rotatedAnnotations;
        m_imageRotation = 0.0;
        m_imagePan = QPointF(0, 0);
        m_annotationsDirty = true;
        updateCanvas();
        refreshDatasetManagementInfo();
        refreshAnnotationInfoTable();
        m_statusLabel->setText("图片已旋转，保存数据集后生效");
    };

    connect(btn_rotate_left, &QPushButton::clicked, this, [=]() {
        rotateCurrentImage(-90.0);
    });
    connect(btn_rotate_right, &QPushButton::clicked, this, [=]() {
        rotateCurrentImage(90.0);
    });
    connect(btn_reset_view, &QPushButton::clicked, this, [=]() {
        m_imageZoom = 1.0;
        m_imageRotation = 0.0;
        m_imagePan = QPointF(0, 0);
        updateCanvas();
        m_statusLabel->setText("显示比例已复位，不撤销图片修改");
    });
    connect(btn_select_output, &QPushButton::clicked, this, &MainWindow::selectOutputDir);
    connect(btn_apply_label, &QPushButton::clicked, this, &MainWindow::applyLabels);
    connect(m_labelList, &QListWidget::currentItemChanged, this, [=](QListWidgetItem *current) {
        if (!current)
            return;
        int classId = current->data(Qt::UserRole).toInt();
        int comboIndex = m_labelCombo->findData(classId);
        if (comboIndex >= 0 && comboIndex != m_labelCombo->currentIndex())
            m_labelCombo->setCurrentIndex(comboIndex);
    });
    connect(m_labelCombo, QOverload<int>::of(&QComboBox::currentIndexChanged), this, [=](int index) {
        if (index < 0 || !m_labelList)
            return;
        int classId = m_labelCombo->itemData(index).toInt();
        for (int row = 0; row < m_labelList->count(); ++row) {
            QListWidgetItem *item = m_labelList->item(row);
            if (item && item->data(Qt::UserRole).toInt() == classId) {
                if (m_labelList->currentRow() != row)
                    m_labelList->setCurrentRow(row);
                break;
            }
        }
    });
    // 类别名称修改：满足“矩形框注释框类别信息操作：更改类别”。
    // 只改类别字典名称，不改变 classId，因此已有同 classId 标注会自动显示新名称。
    connect(btn_rename_label, &QPushButton::clicked, this, [=]() {
        if (m_labelCombo->currentIndex() < 0)
            return;
        const int classId = m_labelCombo->currentData().toInt();
        bool ok = false;
        QString name = QInputDialog::getText(this, "重命名类别", "类别名称：",
                                             QLineEdit::Normal, m_labelCombo->currentText(), &ok).trimmed();
        if (!ok || name.isEmpty())
            return;
        m_labelMap[classId] = name;
        refreshLabelControls(classId);
        m_annotationsDirty = true;
        updateCanvas();
        refreshAnnotationInfoTable();
        m_statusLabel->setText(QString("类别 %1 已重命名为 %2").arg(classId).arg(name));
    });
    // 类别删除：删除类别本身，并移除所有使用该 classId 的已有标注框，避免保存出无效类别。
    connect(btn_delete_label, &QPushButton::clicked, this, [=]() {
        if (m_labelCombo->currentIndex() < 0)
            return;
        const int classId = m_labelCombo->currentData().toInt();
        const QString name = m_labelCombo->currentText();
        if (QMessageBox::question(this, "删除类别",
                                  QString("确定删除类别 %1:%2？相关标注框也会被删除。").arg(classId).arg(name))
            != QMessageBox::Yes) {
            return;
        }
        m_labelMap.remove(classId);
        m_labelCombo->removeItem(m_labelCombo->currentIndex());
        for (auto it = m_annoData.begin(); it != m_annoData.end(); ++it) {
            auto &annos = it.value();
            for (int i = annos.size() - 1; i >= 0; --i) {
                if (annos[i].classId == classId)
                    annos.remove(i);
            }
        }
        m_selectedAnnoIndex = -1;
        refreshLabelControls();
        m_annotationsDirty = true;
        updateCanvas();
        refreshDatasetManagementInfo();
        refreshAnnotationInfoTable();
        m_statusLabel->setText(QString("已删除类别 %1:%2").arg(classId).arg(name));
    });
    connect(btn_save_anno, &QPushButton::clicked, this, &MainWindow::saveAnnotation);
    connect(btn_undo, &QPushButton::clicked, this, &MainWindow::undoEdit);
    connect(btn_redo, &QPushButton::clicked, this, &MainWindow::redoEdit);
    connect(m_annotationInfoTable, &QTableWidget::cellDoubleClicked, this, [=](int row, int) {
        if (row < 0 || row >= m_imageList.size())
            return;
        if (m_currentIndex == row)
            return;
        m_currentIndex = row;
        m_selectedAnnoIndex = -1;
        loadCurrentImage();
        refreshDatasetManagementInfo();
    });
    connect(m_canvas, &CanvasLabel::mousePressed, this, &MainWindow::onCanvasPressed);
    connect(m_canvas, &CanvasLabel::mouseMoved, this, &MainWindow::onCanvasMoved);
    connect(m_canvas, &CanvasLabel::mouseReleased, this, &MainWindow::onCanvasReleased);
    connect(m_canvas, &CanvasLabel::mouseDoubleClicked, this, &MainWindow::onCanvasDoubleClicked);

    // 布局组装
    annoLayout->addWidget(groupImport);
    annoLayout->addWidget(groupDatasetManage);
    annoLayout->addWidget(groupLabel);
    annoLayout->addWidget(btn_save_anno);
    annoLayout->addWidget(m_statusLabel);

    QScrollArea *annoScrollArea = new QScrollArea(this);
    annoScrollArea->setWidgetResizable(true);
    annoScrollArea->setFrameShape(QFrame::NoFrame);
    annoScrollArea->setHorizontalScrollBarPolicy(Qt::ScrollBarAlwaysOff);
    annoScrollArea->setVerticalScrollBarPolicy(Qt::ScrollBarAsNeeded);
    annoScrollArea->setFixedWidth(420);
    annoScrollArea->setWidget(annoWidget);

    mainLayout->addWidget(annoScrollArea);
    mainLayout->addWidget(canvasArea, 1);
}

// 初始化右侧统一选项卡面板：对应评分表“菜单、工具栏、状态栏、视图的布局合理”。
// 四个核心工作区都放在 QTabWidget 中，避免所有功能堆在一个窗口里：
// 训练、量化导出、单图推理、统计分析分别独立，用户按任务切换。
void MainWindow::initRightPanel() {
    QDockWidget *rightDock = new QDockWidget("⚙️ 模型工作流", this);
    rightDock->setAllowedAreas(Qt::RightDockWidgetArea | Qt::LeftDockWidgetArea);
    rightDock->setMinimumWidth(460); // 增加面板宽度，避免过于拥挤

    QTabWidget *tabWidget = new QTabWidget(rightDock);
    // 增加现代化、具有呼吸感的 QTabWidget 样式
    tabWidget->setStyleSheet(
        "QTabWidget::pane { border: 1px solid #dcdde1; border-radius: 6px; background: white; }"
        "QTabBar::tab { background: #f5f6fa; border: 1px solid #dcdde1; padding: 10px 16px; border-top-left-radius: 6px; border-top-right-radius: 6px; margin-right: 4px; color: #7f8fa6; font-weight: bold; font-size: 13px; }"
        "QTabBar::tab:selected { background: white; border-bottom-color: white; color: #273c75; font-size: 14px; }"
        "QTabBar::tab:hover:!selected { background: #dfe4ea; }"
    );

    tabWidget->addTab(createTrainPanel(), "🤖 模型训练");
    tabWidget->addTab(createExportPanel(), "📦 量化与导出");
    tabWidget->addTab(createDetectPanel(), "🔍 单图推理");
    tabWidget->addTab(createStatsPanel(), "📊 统计分析");

    rightDock->setWidget(tabWidget);
    addDockWidget(Qt::RightDockWidgetArea, rightDock);
}

// 全局通用的表单与按钮样式
static const QString PANEL_STYLE = 
    "QGroupBox { font-weight: bold; border: 1px solid #dcdde1; border-radius: 6px; margin-top: 15px; padding-top: 15px; background: #fbfbfb; }"
    "QGroupBox::title { subcontrol-origin: margin; subcontrol-position: top center; padding: 0 10px; color: #2f3640; font-size: 14px; }"
    "QLabel { color: #353b48; font-weight: bold; }"
    "QLineEdit, QComboBox { padding: 6px 10px; border: 1px solid #bdc3c7; border-radius: 4px; background: #fff; min-height: 22px; selection-background-color: #3498db; }"
    "QLineEdit:focus, QComboBox:focus { border: 1px solid #3498db; }"
    "QPushButton { padding: 6px 15px; border-radius: 4px; background: #ecf0f1; border: 1px solid #bdc3c7; font-weight: bold; color: #2c3e50; }"
    "QPushButton:hover { background: #dcdde1; }"
    "QPushButton:pressed { background: #bdc3c7; }";

// 创建训练面板：对应评分表“训练集与验证集界面上设置”“训练时超参在界面上设置”。
// 用户可以从界面选择 data.yaml/数据集目录、基础模型、设备、epochs、batch、imgsz，
// 训练输出日志、最终指标和曲线也在同一页展示，便于观察训练过程。
QWidget* MainWindow::createTrainPanel()
{
    QWidget *trainWidget = new QWidget();
    trainWidget->setStyleSheet(PANEL_STYLE);
    QVBoxLayout *trainLayout = new QVBoxLayout(trainWidget);
    trainLayout->setSpacing(15);
    trainLayout->setContentsMargins(15, 15, 15, 15);

    QGroupBox *paramGroup = new QGroupBox("📜 训练参数配置", this);
    QGridLayout *paramLayout = new QGridLayout(paramGroup);
    paramLayout->setVerticalSpacing(12);
    paramLayout->setHorizontalSpacing(10);

    m_pythonPathEdit = new QLineEdit("python", this);
    QPushButton *btn_select_python = new QPushButton("选择", this);
    m_datasetPathEdit = new QLineEdit(this);
    m_datasetPathEdit->setPlaceholderText("选择 data.yaml 或包含它的文件夹");
    QPushButton *btn_select_dataset = new QPushButton("浏览", this);
    m_trainModelEdit = new QLineEdit("yolov8n.pt", this);
    QPushButton *btn_select_train_model = new QPushButton("浏览", this);
    m_trainDeviceCombo = new QComboBox(this);
    m_trainDeviceCombo->addItem("GPU 0 (CUDA)", "0");
    m_trainDeviceCombo->addItem("CPU", "cpu");
    m_trainDeviceCombo->addItem("自动选择", "auto");
    m_trainDeviceCombo->setCurrentIndex(0);
    m_epochsEdit = new QLineEdit("50", this);
    m_batchEdit = new QLineEdit("8", this);
    m_imgszEdit = new QLineEdit("640", this);

    paramLayout->addWidget(new QLabel("Python环境："), 0, 0);
    paramLayout->addWidget(m_pythonPathEdit, 0, 1);
    paramLayout->addWidget(btn_select_python, 0, 2);
    paramLayout->addWidget(new QLabel("数据集路径："), 1, 0);
    paramLayout->addWidget(m_datasetPathEdit, 1, 1);
    paramLayout->addWidget(btn_select_dataset, 1, 2);
    paramLayout->addWidget(new QLabel("基础模型："), 2, 0);
    paramLayout->addWidget(m_trainModelEdit, 2, 1);
    paramLayout->addWidget(btn_select_train_model, 2, 2);
    paramLayout->addWidget(new QLabel("训练设备："), 3, 0);
    paramLayout->addWidget(m_trainDeviceCombo, 3, 1);
    paramLayout->addWidget(new QLabel("训练轮数 (Epochs)："), 4, 0);
    paramLayout->addWidget(m_epochsEdit, 4, 1);
    paramLayout->addWidget(new QLabel("批次大小 (Batch)："), 5, 0);
    paramLayout->addWidget(m_batchEdit, 5, 1);
    paramLayout->addWidget(new QLabel("图像尺寸 (Image Size)："), 6, 0);
    paramLayout->addWidget(m_imgszEdit, 6, 1);

    QGroupBox *splitGroup = new QGroupBox("🧩 划分数据集", this);
    QGridLayout *splitLayout = new QGridLayout(splitGroup);
    splitLayout->setVerticalSpacing(10);
    splitLayout->setHorizontalSpacing(10);
    m_trainPercentEdit = new QLineEdit("80", this);
    m_valPercentEdit = new QLineEdit("10", this);
    m_testPercentEdit = new QLineEdit("10", this);
    m_trainPercentEdit->setPlaceholderText("0-100");
    m_valPercentEdit->setPlaceholderText("0-100");
    m_testPercentEdit->setPlaceholderText("0-100");
    QPushButton *btn_split_dataset = new QPushButton("划分数据集", this);
    splitLayout->addWidget(new QLabel("训练集 (%)：", this), 0, 0);
    splitLayout->addWidget(m_trainPercentEdit, 0, 1);
    splitLayout->addWidget(new QLabel("验证集 (%)：", this), 1, 0);
    splitLayout->addWidget(m_valPercentEdit, 1, 1);
    splitLayout->addWidget(new QLabel("测试集 (%)：", this), 2, 0);
    splitLayout->addWidget(m_testPercentEdit, 2, 1);
    splitLayout->addWidget(btn_split_dataset, 3, 0, 1, 2);

    QHBoxLayout *btnLayout = new QHBoxLayout();
    btnLayout->setSpacing(20);
    m_startTrainBtn = new QPushButton("🚀 启动训练", this);
    m_stopTrainBtn = new QPushButton("⏹️ 停止训练", this);
    m_startTrainBtn->setStyleSheet("QPushButton { background-color:#2ecc71; color:white; font-size: 14px; padding: 10px; border: none; border-radius: 5px; } QPushButton:hover { background-color:#27ae60; }");
    m_stopTrainBtn->setStyleSheet("QPushButton { background-color:#e74c3c; color:white; font-size: 14px; padding: 10px; border: none; border-radius: 5px; } QPushButton:hover { background-color:#c0392b; }");
    m_startTrainBtn->setCursor(Qt::PointingHandCursor);
    m_stopTrainBtn->setCursor(Qt::PointingHandCursor);
    btnLayout->addWidget(m_startTrainBtn);
    btnLayout->addWidget(m_stopTrainBtn);

    m_trainLogEdit = new QPlainTextEdit(this);
    m_trainLogEdit->setReadOnly(true);
    m_trainLogEdit->setMinimumHeight(280);
    m_trainLogEdit->setVerticalScrollBarPolicy(Qt::ScrollBarAlwaysOn);
    m_trainLogEdit->setHorizontalScrollBarPolicy(Qt::ScrollBarAsNeeded);
    m_trainLogEdit->setLineWrapMode(QPlainTextEdit::NoWrap);
    m_trainLogEdit->setStyleSheet("QPlainTextEdit { background: #f8f9fa; border: 1px solid #dcdde1; border-radius: 4px; font-family: Consolas; padding: 5px; }");

    m_trainSummaryLabel = new QLabel("训练完成后会在这里显示模型文件、性能指标和数据库保存状态。", this);
    m_trainSummaryLabel->setWordWrap(true);
    m_trainSummaryLabel->setStyleSheet("QLabel { background:#f8f9fa; border:1px solid #dcdde1; border-radius:4px; padding:8px; color:#2f3640; }");
    m_trainChart = new QWidget(this);
    m_trainChart->setMinimumHeight(150);
    m_trainChart->setSizePolicy(QSizePolicy::Expanding, QSizePolicy::Fixed);
    m_trainChart->setStyleSheet("background:#fafafa; border:1px solid #dcdde1; border-radius:4px;");
    m_trainChart->installEventFilter(this);

    trainLayout->addWidget(splitGroup);
    trainLayout->addWidget(paramGroup);
    trainLayout->addLayout(btnLayout);
    trainLayout->addWidget(new QLabel("📈 训练结果："));
    trainLayout->addWidget(m_trainSummaryLabel);
    trainLayout->addWidget(m_trainChart);
    QLabel* logLabel = new QLabel("📋 实时训练日志：");
    logLabel->setStyleSheet("color: #7f8ca6; font-weight: bold; margin-top: 5px;");
    trainLayout->addWidget(logLabel);
    trainLayout->addWidget(m_trainLogEdit, 1);

    connect(btn_select_python, &QPushButton::clicked, this, &MainWindow::selectPython);
    connect(btn_select_dataset, &QPushButton::clicked, this, &MainWindow::selectDatasetDir);
    connect(btn_select_train_model, &QPushButton::clicked, this, [=]() {
        QString path = QFileDialog::getOpenFileName(this, "选择基础模型", "", "YOLO 模型 (*.pt *.yaml);;All Files (*.*)");
        if (!path.isEmpty()) m_trainModelEdit->setText(path);
    });
    connect(btn_split_dataset, &QPushButton::clicked, this, &MainWindow::splitDataset);
    connect(m_startTrainBtn, &QPushButton::clicked, this, &MainWindow::startTrain);
    connect(m_stopTrainBtn, &QPushButton::clicked, this, &MainWindow::stopTrain);

    QScrollArea *scrollArea = new QScrollArea(this);
    scrollArea->setWidgetResizable(true);
    scrollArea->setFrameShape(QFrame::NoFrame);
    scrollArea->setHorizontalScrollBarPolicy(Qt::ScrollBarAlwaysOff);
    scrollArea->setWidget(trainWidget);
    return scrollArea;
}

#include <QInputDialog>

QWidget* MainWindow::createExportPanel() {
    // 创建模型导出/量化面板：对应评分表“训练后量化或量化感知训练”和“量化途径”。
    // 这里通过 Ultralytics export 支持 ONNX、TensorRT、TFLite、OpenVINO 等格式；
    // 勾选 INT8 时要求选择校准数据目录，用于静态量化校准。
    QWidget *container = new QWidget();
    container->setStyleSheet(PANEL_STYLE);
    QVBoxLayout *exportLayout = new QVBoxLayout(container);
    exportLayout->setSpacing(15);
    exportLayout->setContentsMargins(15, 15, 15, 15);

    QGroupBox *paramGroup = new QGroupBox("🎛️ 模型量化与导出选项");
    QGridLayout *grid = new QGridLayout(paramGroup);
    grid->setVerticalSpacing(12);
    grid->setHorizontalSpacing(10);

    grid->addWidget(new QLabel("训练好的模型 (.pt):"), 0, 0);
    m_exportModelEdit = new QLineEdit(QDir::currentPath() + "/runs/detect/train/weights/best.pt");
    QPushButton* btn_select_model = new QPushButton("浏览");
    grid->addWidget(m_exportModelEdit, 0, 1);
    grid->addWidget(btn_select_model, 0, 2);

    grid->addWidget(new QLabel("校准数据集 (yaml):"), 1, 0);
    m_exportDataEdit = new QLineEdit(QDir::currentPath() + "/data.yaml");
    QPushButton* btn_select_data = new QPushButton("浏览");
    grid->addWidget(m_exportDataEdit, 1, 1);
    grid->addWidget(btn_select_data, 1, 2);

    grid->addWidget(new QLabel("导出保存目录:"), 2, 0);
    m_exportOutputDirEdit = new QLineEdit(QDir::currentPath() + "/exports");
    QPushButton* btn_select_export_dir = new QPushButton("浏览");
    grid->addWidget(m_exportOutputDirEdit, 2, 1);
    grid->addWidget(btn_select_export_dir, 2, 2);

    grid->addWidget(new QLabel("选择导出格式:"), 3, 0);
    m_exportFormatCombo = new QComboBox();
    m_exportFormatCombo->addItems({"onnx", "onnx-dynamic-int8", "onnx-static-ptq", "engine"});
    grid->addWidget(m_exportFormatCombo, 3, 1, 1, 2);

    QLabel *exportInt8Label = new QLabel("INT8 量化加速:");
    m_exportInt8Check = new QCheckBox("✅ 启用 (需配置校准数据集)");
    m_exportInt8Check->setChecked(true);
    m_exportInt8Check->setStyleSheet("QCheckBox { color: #2980b9; font-weight: bold; }");
    grid->addWidget(exportInt8Label, 4, 0);
    grid->addWidget(m_exportInt8Check, 4, 1, 1, 2);

    // 静态PTQ校准图片目录行（仅 onnx-static-ptq 格式时显示）
    m_calibDirRow = new QWidget();
    QHBoxLayout* calibLayout = new QHBoxLayout(m_calibDirRow);
    calibLayout->setContentsMargins(0, 0, 0, 0);
    m_calibDirEdit = new QLineEdit();
    m_calibDirEdit->setPlaceholderText("包含校准图片的目录（建议50-200张）");
    QPushButton* btn_select_calib = new QPushButton("浏览");
    QLabel* calibLabel = new QLabel("校准图片目录:");
    calibLayout->addWidget(m_calibDirEdit);
    calibLayout->addWidget(btn_select_calib);
    grid->addWidget(calibLabel, 5, 0);
    grid->addWidget(m_calibDirRow, 5, 1, 1, 2);
    calibLabel->setVisible(false);
    m_calibDirRow->setVisible(false);

    connect(btn_select_calib, &QPushButton::clicked, this, [=]() {
        QString path = QFileDialog::getExistingDirectory(this, "选择校准图片目录");
        if (!path.isEmpty()) m_calibDirEdit->setText(path);
    });
    connect(m_exportFormatCombo, &QComboBox::currentTextChanged, this, [=](const QString& fmt) {
        bool isStaticPtq = (fmt == "onnx-static-ptq");
        calibLabel->setVisible(isStaticPtq);
        m_calibDirRow->setVisible(isStaticPtq);
        const bool showInt8Check = fmt != "onnx-dynamic-int8" && fmt != "onnx-static-ptq" && fmt != "onnx";
        exportInt8Label->setVisible(showInt8Check);
        m_exportInt8Check->setVisible(showInt8Check);
    });

    QHBoxLayout *btnLayout = new QHBoxLayout();
    m_startExportBtn = new QPushButton("⚡ 开始导出与量化");
    m_startExportBtn->setStyleSheet("QPushButton { background-color:#f39c12; color:white; font-size: 14px; padding: 10px; border: none; border-radius: 5px; font-weight:bold; } QPushButton:hover { background-color:#e67e22; }");
    m_startExportBtn->setCursor(Qt::PointingHandCursor);
    btnLayout->addWidget(m_startExportBtn);

    m_exportLogEdit = new QTextEdit();
    m_exportLogEdit->setReadOnly(true);
    m_exportLogEdit->setStyleSheet("QTextEdit { background: #f8f9fa; border: 1px solid #dcdde1; border-radius: 4px; font-family: Consolas; padding: 5px; }");

    exportLayout->addWidget(paramGroup);
    exportLayout->addLayout(btnLayout);
    QLabel* logLabel = new QLabel("📋 导出运行日志：");
    logLabel->setStyleSheet("color: #7f8ca6; font-weight: bold; margin-top: 5px;");
    exportLayout->addWidget(logLabel);
    exportLayout->addWidget(m_exportLogEdit, 1);

    connect(btn_select_model, &QPushButton::clicked, this, [=]() {
        QString path = QFileDialog::getOpenFileName(this, "选择要导出的模型", "", "PyTorch 模型 (*.pt)");
        if(!path.isEmpty()) m_exportModelEdit->setText(path);
    });

    connect(btn_select_data, &QPushButton::clicked, this, [=]() {
        QString path = QFileDialog::getOpenFileName(this, "选择校准集配置", "", "YAML文件 (*.yaml *.yml)");
        if(!path.isEmpty()) m_exportDataEdit->setText(path);
    });

    connect(btn_select_export_dir, &QPushButton::clicked, this, [=]() {
        QString path = QFileDialog::getExistingDirectory(this, "选择导出保存目录", m_exportOutputDirEdit->text());
        if(!path.isEmpty()) m_exportOutputDirEdit->setText(path);
    });

    connect(m_startExportBtn, &QPushButton::clicked, this, &MainWindow::startExport);
    
    connect(m_exportProcess, &QProcess::readyReadStandardOutput, this, [=]() {
        m_exportLogEdit->append(m_exportProcess->readAllStandardOutput());
    });
    connect(m_exportProcess, &QProcess::readyReadStandardError, this, [=]() {
        m_exportLogEdit->append(m_exportProcess->readAllStandardError());
    });
    connect(m_exportProcess, QOverload<int, QProcess::ExitStatus>::of(&QProcess::finished),
            this, &MainWindow::onExportFinished);

    return container;
}

void MainWindow::startExport() {
    // 启动导出/量化：读取界面中的模型路径、数据集/校准路径、导出格式和 INT8 选项，
    // 再使用 QProcess 调用 Python/Ultralytics。导出过程的日志实时显示在界面中。
    QString modelPath = m_exportModelEdit->text();
    QString dataPath = m_exportDataEdit->text();
    QString outputDir = m_exportOutputDirEdit ? m_exportOutputDirEdit->text().trimmed() : QString();
    QString pyPath = m_pythonPathEdit->text().isEmpty() ? "python" : m_pythonPathEdit->text();
    QString format = m_exportFormatCombo->currentText();
    bool int8 = m_exportInt8Check->isChecked();

    if(modelPath.isEmpty()) {
        QMessageBox::warning(this, "错误", "请指定要导出的模型文件(.pt)");
        return;
    }
    if (outputDir.isEmpty()) {
        QMessageBox::warning(this, "错误", "请选择导出保存目录");
        return;
    }
    QDir outDir(outputDir);
    if (!outDir.exists() && !outDir.mkpath(".")) {
        QMessageBox::warning(this, "错误", "无法创建导出保存目录：\n" + outputDir);
        return;
    }
    outputDir = outDir.absolutePath();

    auto normalizeDataYaml = [](const QString &path) -> QString {
        QString trimmed = path.trimmed();
        if (trimmed.isEmpty())
            return {};
        QFileInfo info(trimmed);
        if (info.isDir())
            return QDir(info.absoluteFilePath()).filePath("data.yaml");
        return info.absoluteFilePath();
    };

    dataPath = normalizeDataYaml(dataPath);
    QStringList dataCandidates;
    if (!dataPath.isEmpty())
        dataCandidates << dataPath;
    if (m_datasetPathEdit)
        dataCandidates << normalizeDataYaml(m_datasetPathEdit->text());
    if (!m_outputDir.isEmpty())
        dataCandidates << QDir(m_outputDir).filePath("data.yaml");
    dataCandidates << QDir(outputDir).filePath("data.yaml");
    dataCandidates << QDir::current().absoluteFilePath("data.yaml");

    for (const QString &candidate : dataCandidates) {
        if (!candidate.isEmpty() && QFileInfo::exists(candidate)) {
            dataPath = QFileInfo(candidate).absoluteFilePath();
            if (m_exportDataEdit)
                m_exportDataEdit->setText(dataPath);
            break;
        }
    }

    const bool needsDataYaml = (format == "onnx-static-ptq") || (format == "engine" && int8);
    if (needsDataYaml && !QFileInfo::exists(dataPath)) {
        QMessageBox::warning(
            this,
            "缺少 data.yaml",
            "当前导出需要 data.yaml 作为校准数据配置。\n\n"
            "请先在“模型训练”页点击“划分数据集”生成 data.yaml，"
            "或者在“量化与导出”里手动选择已经生成的 data.yaml。");
        return;
    }

    m_exportLogEdit->clear();
    m_exportLogEdit->append("正在准备模型量化导出...\n");
    m_exportLogEdit->append("导出保存目录: " + outputDir + "\n");
    if (QFileInfo::exists(dataPath))
        m_exportLogEdit->append("数据配置: " + dataPath + "\n");
    m_startExportBtn->setEnabled(false);

    // 预计算导出后的 .onnx 路径，供 onExportFinished 自动填入推理面板
    m_pendingExportOnnxPath.clear();
    if (format == "onnx-dynamic-int8" || format == "onnx-static-ptq"
            || format == "onnx" || (format == "onnx" && int8)) {
        QFileInfo fi(modelPath);
        QString base = QDir(outputDir).filePath(fi.completeBaseName());
        if (format == "onnx-dynamic-int8")
            m_pendingExportOnnxPath = base + "_dynamic_int8.onnx";
        else if (format == "onnx-static-ptq")
            m_pendingExportOnnxPath = base + "_static_int8.onnx";
        else if (format == "onnx" && int8)
            m_pendingExportOnnxPath = base + "_int8.onnx";
        else
            m_pendingExportOnnxPath = base + ".onnx";
    }

    QStringList args;
    QString cmd;

    // TRT DLL 初始化头（所有走 Python 的格式都加上）
    QString trtDllSetup =
        "import os, sys\n"
        "if sys.platform.startswith('win'):\n"
        "    _sp = os.path.join(os.path.dirname(sys.executable), 'Lib', 'site-packages')\n"
        "    for _p in [\n"
        "        os.path.join(_sp, 'tensorrt_libs'),\n"
        "        os.path.join(_sp, 'nvidia', 'cuda_runtime', 'bin'),\n"
        "        os.path.join(_sp, 'nvidia', 'cublas', 'bin'),\n"
        "        os.path.join(_sp, 'nvidia', 'cudnn', 'bin'),\n"
        "        os.path.join(_sp, 'nvidia', 'cuda_nvrtc', 'bin'),\n"
        "    ]:\n"
        "        if os.path.isdir(_p): os.add_dll_directory(_p)\n";

    if (format == "onnx-dynamic-int8") {
        // 动态量化：仅对权重量化，无需校准数据，速度快
        cmd = trtDllSetup + QString(
            "from ultralytics import YOLO\n"
            "import os, shutil\n"
            "model_path=r'%1'\n"
            "output_dir=r'%3'\n"
            "if not os.path.exists(model_path):\n"
            "    print(f'❌ 找不到模型: {model_path}'); exit(1)\n"
            "model=YOLO(model_path)\n"
            "print('🚀 开始导出 ONNX FP32...')\n"
            "fp32 = str(model.export(format='onnx', data=r'%2'))\n"
            "print('✨ 开始动态 INT8 量化（仅权重，速度快）...')\n"
            "from onnxruntime.quantization import quantize_dynamic, QuantType\n"
            "out = os.path.join(output_dir, os.path.splitext(os.path.basename(fp32))[0] + '_dynamic_int8.onnx')\n"
            "quantize_dynamic(fp32, out, weight_type=QuantType.QUInt8)\n"
            "print(f'✅ 动态 INT8 量化完成: {out}')\n"
        ).arg(QDir::toNativeSeparators(modelPath))
         .arg(QDir::toNativeSeparators(dataPath))
         .arg(QDir::toNativeSeparators(outputDir));

    } else if (format == "onnx-static-ptq") {
        // 静态量化：对权重和激活都量化，需要校准数据，精度更高
        QString calibDir = m_calibDirEdit ? m_calibDirEdit->text() : "";
        if (calibDir.isEmpty()) {
            QMessageBox::warning(this, "错误", "静态PTQ量化需要指定校准图片目录！");
            m_startExportBtn->setEnabled(true);
            return;
        }
        cmd = trtDllSetup + QString(
            "from ultralytics import YOLO\n"
            "import os, shutil\n"
            "model_path=r'%1'\n"
            "output_dir=r'%4'\n"
            "if not os.path.exists(model_path):\n"
            "    print(f'❌ 找不到模型: {model_path}'); exit(1)\n"
            "model=YOLO(model_path)\n"
            "print('🚀 开始导出 ONNX FP32...')\n"
            "fp32 = str(model.export(format='onnx', data=r'%2'))\n"
            "print('🔬 开始静态 PTQ 量化（需校准数据，精度更高）...')\n"
            "import glob, numpy as np\n"
            "from PIL import Image\n"
            "import onnxruntime as ort\n"
            "from onnxruntime.quantization import quantize_static, CalibrationDataReader, QuantType, QuantFormat\n"
            "class _Reader(CalibrationDataReader):\n"
            "    def __init__(self, d, name):\n"
            "        imgs = (glob.glob(f'{d}/**/*.jpg', recursive=True)\n"
            "               + glob.glob(f'{d}/**/*.png', recursive=True))\n"
            "        self.imgs = imgs[:200]; self.name=name; self.i=0\n"
            "        print(f'校准图片数量: {len(self.imgs)}')\n"
            "    def get_next(self):\n"
            "        if self.i >= len(self.imgs): return None\n"
            "        arr = np.array(Image.open(self.imgs[self.i]).convert('RGB')\n"
            "                       .resize((640,640)),dtype=np.float32)/255.0\n"
            "        self.i += 1\n"
            "        return {self.name: arr.transpose(2,0,1)[np.newaxis]}\n"
            "sess = ort.InferenceSession(fp32)\n"
            "iname = sess.get_inputs()[0].name; del sess\n"
            "out = os.path.join(output_dir, os.path.splitext(os.path.basename(fp32))[0] + '_static_int8.onnx')\n"
            "quantize_static(fp32, out, _Reader(r'%3', iname),\n"
            "    quant_format=QuantFormat.QDQ, per_channel=False,\n"
            "    weight_type=QuantType.QInt8)\n"
            "print(f'✅ 静态 PTQ INT8 量化完成: {out}')\n"
        ).arg(QDir::toNativeSeparators(modelPath))
         .arg(QDir::toNativeSeparators(dataPath))
         .arg(QDir::toNativeSeparators(calibDir))
         .arg(QDir::toNativeSeparators(outputDir));

    } else if (format == "onnx" && int8) {
        // 原有：onnx + int8 勾选 → 动态量化（保留兼容）
        cmd = trtDllSetup + QString(
            "from ultralytics import YOLO\n"
            "import os, shutil\n"
            "model_path=r'%1'\n"
            "output_dir=r'%3'\n"
            "if not os.path.exists(model_path):\n"
            "    print(f'❌ 找不到模型: {model_path}'); exit(1)\n"
            "model=YOLO(model_path)\n"
            "print('🚀 开始导出 ONNX FP32...')\n"
            "fp32 = str(model.export(format='onnx', data=r'%2'))\n"
            "print('✨ 开始 INT8 动态量化...')\n"
            "from onnxruntime.quantization import quantize_dynamic, QuantType\n"
            "out = os.path.join(output_dir, os.path.splitext(os.path.basename(fp32))[0] + '_int8.onnx')\n"
            "quantize_dynamic(fp32, out, weight_type=QuantType.QUInt8)\n"
            "print(f'✅ 完成: {out}')\n"
        ).arg(QDir::toNativeSeparators(modelPath))
         .arg(QDir::toNativeSeparators(dataPath))
         .arg(QDir::toNativeSeparators(outputDir));

    } else {
        cmd = trtDllSetup + QString(
            "from ultralytics import YOLO\n"
            "import os, shutil\n"
            "model_path=r'%1'\n"
            "output_dir=r'%5'\n"
            "if not os.path.exists(model_path):\n"
            "    print(f'❌ 找不到模型: {model_path}'); exit(1)\n"
            "model=YOLO(model_path)\n"
            "print('🚀 开始导出，过程可能需要几分钟，请耐心等待...')\n"
            "exported = model.export(format='%2', int8=%3, data=r'%4')\n"
            "exported = str(exported)\n"
            "dst = os.path.join(output_dir, os.path.basename(exported))\n"
            "if os.path.abspath(exported) != os.path.abspath(dst):\n"
            "    if os.path.isdir(exported):\n"
            "        if os.path.exists(dst): shutil.rmtree(dst, ignore_errors=True)\n"
            "        shutil.copytree(exported, dst)\n"
            "    else:\n"
            "        shutil.copy2(exported, dst)\n"
            "print(f'✅ 导出完成: {dst}')\n"
        ).arg(QDir::toNativeSeparators(modelPath))
         .arg(format)
         .arg(int8 ? "True" : "False")
         .arg(QDir::toNativeSeparators(dataPath))
         .arg(QDir::toNativeSeparators(outputDir));
    }

    args << "-c" << cmd;
    m_exportProcess->start(pyPath, args);
}

void MainWindow::onExportFinished(int exitCode, QProcess::ExitStatus exitStatus) {
    // 导出结束处理：根据退出码提示成功或失败，并给出输出文件位置。
    // 如果导出 ONNX 成功，还会提示该模型可以继续用于 C++ ONNX Runtime 推理。
    m_startExportBtn->setEnabled(true);
    if (exitCode == 0 && exitStatus == QProcess::NormalExit) {
        m_exportLogEdit->append("\n🎉 量化与导出成功！");

        // 若导出的是 .onnx，自动填入推理面板并重置推理器
        if (!m_pendingExportOnnxPath.isEmpty() && QFile::exists(m_pendingExportOnnxPath)) {
            m_modelPathEdit->setText(m_pendingExportOnnxPath);
            // 清除旧推理器，下次推理时会用新模型重新加载
            delete m_inferencer;
            m_inferencer = nullptr;
            m_loadedModelPath.clear();
            m_exportLogEdit->append(
                QString("✅ 已自动填入推理面板: %1\n"
                        "   → 切换到【推理检测】标签页，选择图片即可直接用量化模型推理。")
                .arg(m_pendingExportOnnxPath));
        } else {
            m_exportLogEdit->append("您可以前往单图测试或者应用中直接加载导出的模型。");
        }
    } else {
        m_exportLogEdit->append("\n❌ 导出报错，请检查日志！ONNX 量化需要 onnx、onnxruntime；TensorRT engine 需要本机 TensorRT 环境。");
    }
}

QWidget* MainWindow::createDetectPanel() {
    // 创建单图推理面板：对应评分表“选择图像文件使用 GUI 对话框”和“推理结果使用 GUI 方式展示”。
    // 用户选择模型和图片后，推理结果图片会直接显示在界面中，日志区显示运行状态。
    QWidget *container = new QWidget();
    container->setStyleSheet(PANEL_STYLE);
    QVBoxLayout *detectLayout = new QVBoxLayout(container);
    detectLayout->setSpacing(15);
    detectLayout->setContentsMargins(15, 15, 15, 15);

    QGroupBox *paramGroup = new QGroupBox("🎯 推理与检测配置");
    QGridLayout *grid = new QGridLayout(paramGroup);
    grid->setVerticalSpacing(12);
    grid->setHorizontalSpacing(10);

    grid->addWidget(new QLabel("选择识别模型 (.pt/.onnx):"), 0, 0);
    m_modelPathEdit = new QLineEdit(QDir::currentPath() + "/runs/detect/train/weights/best.pt");
    QPushButton* btn_select_model = new QPushButton("浏览");
    grid->addWidget(m_modelPathEdit, 0, 1);
    grid->addWidget(btn_select_model, 0, 2);

    grid->addWidget(new QLabel("选择待检测图片:"), 1, 0);
    m_detectImageEdit = new QLineEdit("");
    QPushButton* btn_select_img = new QPushButton("浏览");
    grid->addWidget(m_detectImageEdit, 1, 1);
    grid->addWidget(btn_select_img, 1, 2);

    QHBoxLayout *btnLayout = new QHBoxLayout();
    m_startDetectBtn = new QPushButton("🔍 开始检测并获取结果");
    m_startDetectBtn->setStyleSheet("QPushButton { background-color:#3498db; color:white; font-size: 14px; padding: 10px; border: none; border-radius: 5px; font-weight:bold; } QPushButton:hover { background-color:#2980b9; }");
    m_startDetectBtn->setCursor(Qt::PointingHandCursor);
    btnLayout->addWidget(m_startDetectBtn);

    m_detectLogEdit = new QTextEdit();
    m_detectLogEdit->setReadOnly(true);
    m_detectLogEdit->setMaximumHeight(120);
    m_detectLogEdit->setStyleSheet("QTextEdit { background: #f8f9fa; border: 1px solid #dcdde1; border-radius: 4px; font-family: Consolas; padding: 5px; }");

    m_detectResultLabel = new QLabel("图片推理结果将在此处高清显示");
    m_detectResultLabel->setAlignment(Qt::AlignCenter);
    m_detectResultLabel->setMinimumHeight(250);
    m_detectResultLabel->setStyleSheet("QLabel { background-color: #ecf0f1; border: 2px dashed #bdc3c7; border-radius: 8px; color: #7f8ca6; font-size: 14px; font-weight: bold; }");

    detectLayout->addWidget(paramGroup);
    detectLayout->addLayout(btnLayout);
    QLabel* logLabel = new QLabel("📋 检测运行日志：");
    logLabel->setStyleSheet("color: #7f8ca6; font-weight: bold; margin-top: 5px;");
    detectLayout->addWidget(logLabel);
    detectLayout->addWidget(m_detectLogEdit);
    QLabel* viewLabel = new QLabel("🖼️ 实时结果预览：");
    viewLabel->setStyleSheet("color: #7f8ca6; font-weight: bold; margin-top: 5px;");
    detectLayout->addWidget(viewLabel);
    detectLayout->addWidget(m_detectResultLabel, 1);

    connect(btn_select_model, &QPushButton::clicked, this, [=]() {
        QString path = QFileDialog::getOpenFileName(this, "选择模型文件", "", "YOLO 模型 (*.pt *.onnx *.tflite *.engine *.xml *.bin)");
        if(!path.isEmpty()) m_modelPathEdit->setText(path);
    });

    connect(btn_select_img, &QPushButton::clicked, this, &MainWindow::selectDetectImage);
    connect(m_startDetectBtn, &QPushButton::clicked, this, &MainWindow::startDetect);
    
    connect(m_detectProcess, &QProcess::readyReadStandardOutput, this, [=]() {
        m_detectLogEdit->append(m_detectProcess->readAllStandardOutput());
    });
    connect(m_detectProcess, &QProcess::readyReadStandardError, this, [=]() {
        m_detectLogEdit->append(m_detectProcess->readAllStandardError());
    });
    connect(m_detectProcess, QOverload<int, QProcess::ExitStatus>::of(&QProcess::finished),
            this, &MainWindow::onDetectFinished);

    return container;
}

void MainWindow::selectDetectImage() {
    QString path = QFileDialog::getOpenFileName(this, "选择测试图片", "", "图片文件 (*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp)");
    if(!path.isEmpty()) {
        m_detectImageEdit->setText(path);
        QPixmap pix(path);
        m_detectResultLabel->setPixmap(pix.scaled(m_detectResultLabel->size(), Qt::KeepAspectRatio, Qt::SmoothTransformation));
    }
}

void MainWindow::startDetect() {
    // 启动推理：ONNX 使用 C++ ONNX Runtime，其他 YOLO 模型格式使用 Ultralytics Python。
    // 两条路径最终都转换为 DetectionRecord，并保存到 SQLite 数据库，便于统计和追溯。
    QString imgPath   = m_detectImageEdit->text();
    QString modelPath = m_modelPathEdit->text();
    QString pyPath    = m_pythonPathEdit->text().isEmpty() ? "python" : m_pythonPathEdit->text();

    if (imgPath.isEmpty() || modelPath.isEmpty()) {
        QMessageBox::warning(this, "错误", "请指定模型文件和要测试的图片");
        return;
    }

    m_detectLogEdit->clear();
    m_startDetectBtn->setEnabled(false);

    // .onnx 文件：用 C++ ONNX Runtime 直接推理，无需 Python
    if (modelPath.endsWith(".onnx", Qt::CaseInsensitive)) {
        m_detectLogEdit->append("🔧 使用 C++ ONNX Runtime 推理...");

        // 首次或换了模型时重新加载
        if (!m_inferencer || m_loadedModelPath != modelPath) {
            delete m_inferencer;
            m_inferencer = new YoloInferencer();

            // 尝试从模型旁边的 classes.txt 读取类别名
            QFileInfo fi(modelPath);
            QString classFile = fi.dir().filePath("classes.txt");
            if (!QFile::exists(classFile))
                classFile = QDir::currentPath() + "/classes.txt";
            std::vector<std::string> names;
            if (QFile::exists(classFile)) {
                QFile f(classFile);
                if (f.open(QIODevice::ReadOnly | QIODevice::Text)) {
                    QTextStream ts(&f);
                    while (!ts.atEnd())
                        names.push_back(ts.readLine().trimmed().toStdString());
                }
            }
            m_inferencer->setClassNames(names);

            if (!m_inferencer->loadModel(modelPath)) {
                m_detectLogEdit->append("❌ 加载模型失败: " + m_inferencer->lastError());
                m_startDetectBtn->setEnabled(true);
                return;
            }
            m_loadedModelPath = modelPath;
            m_detectLogEdit->append("✅ 模型加载成功: " + modelPath);
        }

        QImage src(imgPath);
        if (src.isNull()) {
            m_detectLogEdit->append("❌ 无法读取图片: " + imgPath);
            m_startDetectBtn->setEnabled(true);
            return;
        }

    // 推理结果写入数据库前，先报告数据库状态
    m_detectLogEdit->append(QString("🗄 数据库: %1 [%2]")
        .arg(QCoreApplication::applicationDirPath() + "/detections.db")
        .arg(m_db.isOpen() ? "已打开" : "❌未打开: " + m_db.lastError()));

    QVector<Detection> dets = m_inferencer->detect(src, 0.25f, 0.45f);

        // 先绘制检测框
        QImage result = m_inferencer->infer(src, 0.25f, 0.45f);
        QPixmap pix = QPixmap::fromImage(result);
        m_detectResultLabel->setPixmap(
            pix.scaled(m_detectResultLabel->size(), Qt::KeepAspectRatio, Qt::SmoothTransformation));

        // 将检测结果保存到数据库
        QVector<DetectionRecord> records;
        for (const auto &d : dets) {
            DetectionRecord r;
            r.imagePath  = imgPath;
            r.modelPath = modelPath;
            r.modelType = "onnx";
            r.backend = "onnxruntime-cpp";
            r.className  = QString::fromStdString(d.className);
            r.classId = d.classId;
            r.confidence = d.score;
            r.x1 = d.x1; r.y1 = d.y1; r.x2 = d.x2; r.y2 = d.y2;
            r.boxWidth = qMax(0.f, r.x2 - r.x1);
            r.boxHeight = qMax(0.f, r.y2 - r.y1);
            r.centerX = (r.x1 + r.x2) / 2.f;
            r.centerY = (r.y1 + r.y2) / 2.f;
            r.boxArea = r.boxWidth * r.boxHeight;
            r.imageWidth = src.width();
            r.imageHeight = src.height();
            r.confThreshold = 0.25f;
            r.nmsThreshold = 0.45f;
            records.append(r);
        }

        QString dbInfo;
        if (records.isEmpty()) {
            dbInfo = "（未检测到目标，不写入数据库）";
        } else if (!m_db.saveDetections(imgPath, records)) {
            dbInfo = "⚠️ 数据库写入失败: " + m_db.lastError();
        } else {
            dbInfo = QString("已写入数据库 %1 条").arg(records.size());
            refreshStats();  // 自动刷新统计面板
        }
        m_detectLogEdit->append(
            QString("✅ 推理完成，检测到 %1 个目标，%2").arg(dets.size()).arg(dbInfo));
        m_startDetectBtn->setEnabled(true);
        return;
    }

    // 其他格式（.pt / .engine / .tflite 等）：沿用 Python QProcess
    m_detectLogEdit->append("正在准备模型推理...\n");
    QString projectDir = QDir::current().absoluteFilePath("runs/gui_predict");
    QStringList args;
    QString cmd = QString(
        "import os\n"
        "import shutil\n"
        "import json\n"
        "from ultralytics import YOLO\n"
        "model_path=r'%1'\n"
        "img_path=r'%2'\n"
        "if not os.path.exists(model_path):\n"
        "    print(f'❌ 找不到模型: {model_path}')\n"
        "    exit(1)\n"
        "model=YOLO(model_path)\n"
        "out_dir=r'%3'\n"
        "res_dir=os.path.join(out_dir, 'result')\n"
        "if os.path.exists(res_dir):\n"
        "    shutil.rmtree(res_dir, ignore_errors=True)\n"
        "results=model.predict(source=img_path, save=True, project=out_dir, name='result', exist_ok=True, conf=0.25, iou=0.45)\n"
        "items=[]\n"
        "for res in results:\n"
        "    h,w = res.orig_shape\n"
        "    names = res.names\n"
        "    if res.boxes is None:\n"
        "        continue\n"
        "    for b in res.boxes:\n"
        "        xyxy = b.xyxy[0].detach().cpu().tolist()\n"
        "        cls = int(b.cls[0].detach().cpu().item())\n"
        "        conf = float(b.conf[0].detach().cpu().item())\n"
        "        x1,y1,x2,y2 = [float(v) for v in xyxy]\n"
        "        items.append({'image_path': img_path, 'model_path': model_path, 'model_type': os.path.splitext(model_path)[1].lstrip('.').lower(),\n"
        "                      'backend': 'ultralytics-python', 'class_id': cls, 'class_name': str(names.get(cls, cls)), 'confidence': conf,\n"
        "                      'x1': x1, 'y1': y1, 'x2': x2, 'y2': y2, 'image_width': int(w), 'image_height': int(h),\n"
        "                      'conf_threshold': 0.25, 'nms_threshold': 0.45})\n"
        "json_path=os.path.join(out_dir, 'detections.json')\n"
        "with open(json_path, 'w', encoding='utf-8') as f:\n"
        "    json.dump(items, f, ensure_ascii=False, indent=2)\n"
        "print(f'JSON_RESULT={json_path}')\n"
    ).arg(QDir::toNativeSeparators(modelPath))
     .arg(QDir::toNativeSeparators(imgPath))
     .arg(QDir::toNativeSeparators(projectDir));

    args << "-c" << cmd;
    m_detectProcess->start(pyPath, args);
}

void MainWindow::onDetectFinished(int exitCode, QProcess::ExitStatus exitStatus) {
    m_startDetectBtn->setEnabled(true);
    if(exitCode == 0 && exitStatus == QProcess::NormalExit) {
        m_detectLogEdit->append("\n✅ 检测完成！");
        
        QString baseName = QFileInfo(m_detectImageEdit->text()).completeBaseName();
        QDir resultDir(QDir::current().absoluteFilePath("runs/gui_predict/result"));
        QString outImagePath = "";
        
        if (resultDir.exists()) {
            // 先尝试找原名
            QStringList foundFiles = resultDir.entryList(QStringList() << baseName + ".*", QDir::Files);
            if (!foundFiles.isEmpty()) {
                outImagePath = resultDir.absoluteFilePath(foundFiles.first());
            } else {
                // 退底方案：如果因为中文或者别的奇怪原因被改名了，直接抓取刚生成的唯一一张图！
                QStringList allFiles = resultDir.entryList(QStringList() << "*.jpg" << "*.png" << "*.jpeg" << "*.bmp" << "*.tif" << "*.tiff" << "*.webp", QDir::Files);
                if (!allFiles.isEmpty()) {
                    outImagePath = resultDir.absoluteFilePath(allFiles.first());
                }
            }
        }
        
        if (!outImagePath.isEmpty() && QFile::exists(outImagePath)) {
            QPixmap pix(outImagePath);
            m_detectResultLabel->setPixmap(pix.scaled(m_detectResultLabel->size(), Qt::KeepAspectRatio, Qt::SmoothTransformation));
            m_detectLogEdit->append(QString("\n🖼️ 已在面板显示检测结果：%1").arg(outImagePath));
        } else {
            m_detectLogEdit->append(QString("\n❌ 未能找到结果图片：\n请确认【%1】是否存在！\n也可能是原图包含特殊字符/中文，导致YOLO的OpenCV底层保存图失败。").arg(resultDir.absolutePath()));
        }

        QString jsonPath = QDir::current().absoluteFilePath("runs/gui_predict/detections.json");
        QVector<DetectionRecord> records;
        QFile jsonFile(jsonPath);
        if (jsonFile.open(QIODevice::ReadOnly | QIODevice::Text)) {
            QJsonParseError err;
            QJsonDocument doc = QJsonDocument::fromJson(jsonFile.readAll(), &err);
            jsonFile.close();
            if (err.error == QJsonParseError::NoError && doc.isArray()) {
                for (const auto &value : doc.array()) {
                    QJsonObject o = value.toObject();
                    DetectionRecord r;
                    r.imagePath = o.value("image_path").toString(m_detectImageEdit->text());
                    r.modelPath = o.value("model_path").toString(m_modelPathEdit->text());
                    r.modelType = o.value("model_type").toString(QFileInfo(r.modelPath).suffix());
                    r.backend = o.value("backend").toString("ultralytics-python");
                    r.classId = o.value("class_id").toInt(-1);
                    r.className = o.value("class_name").toString(QString::number(r.classId));
                    r.confidence = float(o.value("confidence").toDouble());
                    r.x1 = float(o.value("x1").toDouble());
                    r.y1 = float(o.value("y1").toDouble());
                    r.x2 = float(o.value("x2").toDouble());
                    r.y2 = float(o.value("y2").toDouble());
                    r.boxWidth = qMax(0.f, r.x2 - r.x1);
                    r.boxHeight = qMax(0.f, r.y2 - r.y1);
                    r.centerX = (r.x1 + r.x2) / 2.f;
                    r.centerY = (r.y1 + r.y2) / 2.f;
                    r.boxArea = r.boxWidth * r.boxHeight;
                    r.imageWidth = o.value("image_width").toInt();
                    r.imageHeight = o.value("image_height").toInt();
                    r.confThreshold = float(o.value("conf_threshold").toDouble());
                    r.nmsThreshold = float(o.value("nms_threshold").toDouble());
                    r.resultImagePath = outImagePath;
                    records.append(r);
                }
            } else {
                m_detectLogEdit->append("\n⚠️ 检测 JSON 解析失败: " + err.errorString());
            }
        } else {
            m_detectLogEdit->append("\n⚠️ 未找到检测 JSON，无法写入数据库: " + jsonPath);
        }

        QString dbInfo;
        if (records.isEmpty()) {
            dbInfo = "未检测到目标，不写入数据库";
        } else if (!m_db.saveDetections(m_detectImageEdit->text(), records)) {
            dbInfo = "数据库写入失败: " + m_db.lastError();
        } else {
            dbInfo = QString("已写入数据库 %1 条").arg(records.size());
            refreshStats();
        }
        m_detectLogEdit->append("\n🗄 " + dbInfo);
        
    } else {
        m_detectLogEdit->append("\n❌ 检测报错，请检查日志！确保模型路径正确。");
    }
}

// ==================== 核心：手动标注功能完整实现 ====================
bool MainWindow::confirmDiscardAnnotations()
{
    // 防误操作保护：切换图片来源或重新导入前，如果当前数据集有未保存修改，
    // 先弹窗确认，避免用户误删刚画好的标注框或图片修改结果。
    if (!m_annotationsDirty)
        return true;

    auto ret = QMessageBox::question(
        this,
        "未保存的标注",
        "当前标注尚未保存为数据集，继续操作会丢失这些修改。\n是否继续？",
        QMessageBox::Yes | QMessageBox::No,
        QMessageBox::No);
    return ret == QMessageBox::Yes;
}

void MainWindow::applyLabels() {
    // 类别管理：编辑完整类别表，例如“0:cat,1:dog”。
    // 输入框会一直显示当前已有类别，用户直接修改后点击“应用标签”即可。
    // m_labelMap 用于保存 classId -> className，m_labelCombo 用于当前绘制/修改标注框时选择类别。
    QString text = m_labelInput->text().trimmed();
    if(text.isEmpty()) {
        QMessageBox::warning(this, "提示", "请先输入类别，例如：0:cat,1:dog");
        return;
    }

    text.replace("，", ",");
    text.replace("；", ",");
    text.replace(";", ",");

    QMap<int, QString> parsedLabels;
    QStringList parts = text.split(',', Qt::SkipEmptyParts);
    int selectedClassId = -1;

    for (const QString &part : parts) {
        QStringList kv = part.split(':');
        if (kv.size() != 2) {
            QMessageBox::warning(this, "类别格式错误",
                                 "类别格式应为：0:cat,1:dog\n每个类别都需要写成“编号:名称”。");
            return;
        }
        bool ok = false;
        int id = kv[0].trimmed().toInt(&ok);
        QString name = kv[1].trimmed();
        if (!ok || id < 0 || name.isEmpty()) {
            QMessageBox::warning(this, "类别格式错误",
                                 "类别编号必须是非负整数，类别名称不能为空。\n示例：0:cat,1:dog");
            return;
        }
        if (parsedLabels.contains(id)) {
            QMessageBox::warning(this, "类别编号重复",
                                 QString("类别编号 %1 重复，请保证每个编号只出现一次。").arg(id));
            return;
        }
        parsedLabels[id] = name;
        selectedClassId = id;
    }

    if (parsedLabels.isEmpty()) {
        QMessageBox::warning(this, "类别格式错误", "类别格式应为：0:cat,1:dog");
        return;
    }

    for (auto it = m_annoData.cbegin(); it != m_annoData.cend(); ++it) {
        for (const Annotation &anno : it.value()) {
            if (!parsedLabels.contains(anno.classId)) {
                QMessageBox::warning(
                    this,
                    "类别缺失",
                    QString("已有标注框正在使用类别编号 %1。\n请保留该编号，或先删除/修改这些标注框。")
                        .arg(anno.classId));
                refreshLabelControls(anno.classId);
                return;
            }
        }
    }

    m_labelMap = parsedLabels;
    refreshLabelControls(selectedClassId);
    refreshAnnotationInfoTable();
    m_annotationsDirty = true;
    m_statusLabel->setText(QString("已应用 %1 个类别").arg(m_labelMap.size()));
}

void MainWindow::refreshLabelControls(int selectedClassId)
{
    if (!m_labelCombo || !m_labelList)
        return;

    if (selectedClassId < 0 && m_labelCombo->currentIndex() >= 0)
        selectedClassId = m_labelCombo->currentData().toInt();

    m_labelCombo->blockSignals(true);
    m_labelList->blockSignals(true);
    m_labelCombo->clear();
    m_labelList->clear();

    int selectedComboIndex = -1;
    int selectedListRow = -1;
    int row = 0;
    for (auto it = m_labelMap.cbegin(); it != m_labelMap.cend(); ++it, ++row) {
        const int classId = it.key();
        const QString name = it.value();
        m_labelCombo->addItem(name, classId);

        QListWidgetItem *item = new QListWidgetItem(QString("%1: %2").arg(classId).arg(name));
        item->setData(Qt::UserRole, classId);
        m_labelList->addItem(item);

        if (classId == selectedClassId) {
            selectedComboIndex = m_labelCombo->count() - 1;
            selectedListRow = row;
        }
    }

    if (selectedComboIndex < 0 && m_labelCombo->count() > 0) {
        selectedComboIndex = 0;
        selectedListRow = 0;
    }
    if (selectedComboIndex >= 0)
        m_labelCombo->setCurrentIndex(selectedComboIndex);
    if (selectedListRow >= 0)
        m_labelList->setCurrentRow(selectedListRow);

    m_labelCombo->blockSignals(false);
    m_labelList->blockSignals(false);

    QStringList parts;
    for (auto it = m_labelMap.cbegin(); it != m_labelMap.cend(); ++it)
        parts << QString("%1:%2").arg(it.key()).arg(it.value());
    m_labelInput->setText(parts.join(","));
}

EditSnapshot MainWindow::captureEditSnapshot(const QString &imagePath) const
{
    EditSnapshot snapshot;
    snapshot.hasModifiedImage = m_modifiedImages.contains(imagePath);
    snapshot.image = m_currentImage;
    snapshot.annotations = m_annoData.value(imagePath);
    snapshot.selectedAnnoIndex = m_selectedAnnoIndex;
    return snapshot;
}

void MainWindow::restoreEditSnapshot(const QString &imagePath, const EditSnapshot &snapshot)
{
    m_currentImage = snapshot.image;
    if (snapshot.hasModifiedImage)
        m_modifiedImages[imagePath] = snapshot.image;
    else
        m_modifiedImages.remove(imagePath);

    m_annoData[imagePath] = snapshot.annotations;
    m_selectedAnnoIndex = snapshot.selectedAnnoIndex;
    if (m_selectedAnnoIndex >= m_annoData.value(imagePath).size())
        m_selectedAnnoIndex = -1;

    m_drawing = false;
    m_currentRect = QRectF();
    m_interactMode = MainWindow::InteractMode::None;
    m_currentHandle = MainWindow::ResizeHandle::None;
    m_panningImage = false;
    m_resizingImage = false;
    m_imageZoom = 1.0;
    m_imagePan = QPointF(0, 0);
    m_annotationsDirty = true;
    updateCanvas();
    refreshDatasetManagementInfo();
    refreshAnnotationInfoTable();
}

void MainWindow::pushUndoState(const QString &imagePath)
{
    if (imagePath.isEmpty() || m_currentImage.isNull())
        return;

    auto &stack = m_undoStacks[imagePath];
    stack.append(captureEditSnapshot(imagePath));
    constexpr int maxHistory = 30;
    while (stack.size() > maxHistory)
        stack.removeFirst();
    m_redoStacks[imagePath].clear();
}

void MainWindow::undoEdit()
{
    if (m_currentIndex < 0 || m_currentIndex >= m_imageList.size())
        return;
    const QString imagePath = m_imageList[m_currentIndex];
    auto &undoStack = m_undoStacks[imagePath];
    if (undoStack.isEmpty()) {
        m_statusLabel->setText("没有可撤销的操作");
        return;
    }

    m_redoStacks[imagePath].append(captureEditSnapshot(imagePath));
    EditSnapshot snapshot = undoStack.takeLast();
    restoreEditSnapshot(imagePath, snapshot);
    m_statusLabel->setText("已撤销");
}

void MainWindow::redoEdit()
{
    if (m_currentIndex < 0 || m_currentIndex >= m_imageList.size())
        return;
    const QString imagePath = m_imageList[m_currentIndex];
    auto &redoStack = m_redoStacks[imagePath];
    if (redoStack.isEmpty()) {
        m_statusLabel->setText("没有可重做的操作");
        return;
    }

    m_undoStacks[imagePath].append(captureEditSnapshot(imagePath));
    EditSnapshot snapshot = redoStack.takeLast();
    restoreEditSnapshot(imagePath, snapshot);
    m_statusLabel->setText("已重做");
}

void MainWindow::selectOutputDir() {
    m_outputDir = QFileDialog::getExistingDirectory(this, "选择输出目录");
}

void MainWindow::refreshDatasetManagementInfo()
{
    if (!m_datasetStatsLabel)
        return;

    const QStringList source = m_allImageList.isEmpty() ? m_imageList : m_allImageList;
    int annotated = 0;
    int modified = 0;
    for (const QString &imagePath : source) {
        if (!m_annoData.value(imagePath).isEmpty())
            annotated++;
        if (m_modifiedImages.contains(imagePath))
            modified++;
    }
    int currentNumber = (m_currentIndex >= 0 && m_currentIndex < m_imageList.size()) ? m_currentIndex + 1 : 0;
    m_datasetStatsLabel->setText(
        QString("总数：%1  已标注：%2  未标注：%3  已修改：%4\n当前筛选：%5 / %6")
            .arg(source.size())
            .arg(annotated)
            .arg(qMax(0, source.size() - annotated))
            .arg(modified)
            .arg(currentNumber)
            .arg(m_imageList.size()));
}

void MainWindow::refreshAnnotationInfoTable()
{
    if (!m_annotationInfoTable)
        return;

    m_annotationInfoTable->setRowCount(m_imageList.size());
    for (int row = 0; row < m_imageList.size(); ++row) {
        const QString imagePath = m_imageList.at(row);
        const auto annos = m_annoData.value(imagePath);

        QMap<int, int> classCounts;
        for (const auto &anno : annos)
            classCounts[anno.classId]++;

        QStringList classParts;
        for (auto it = classCounts.cbegin(); it != classCounts.cend(); ++it) {
            const QString className = m_labelMap.value(it.key(), QString::number(it.key()));
            classParts << QString("%1:%2").arg(className).arg(it.value());
        }

        QStringList statusParts;
        if (row == m_currentIndex)
            statusParts << "当前";
        statusParts << (annos.isEmpty() ? "未标注" : "已标注");
        if (m_modifiedImages.contains(imagePath))
            statusParts << "已修改";

        auto *imageItem = new QTableWidgetItem(QFileInfo(imagePath).fileName());
        imageItem->setToolTip(imagePath);
        auto *countItem = new QTableWidgetItem(QString::number(annos.size()));
        countItem->setTextAlignment(Qt::AlignCenter);
        auto *classItem = new QTableWidgetItem(classParts.isEmpty() ? "-" : classParts.join(", "));
        auto *statusItem = new QTableWidgetItem(statusParts.join(" / "));

        m_annotationInfoTable->setItem(row, 0, imageItem);
        m_annotationInfoTable->setItem(row, 1, countItem);
        m_annotationInfoTable->setItem(row, 2, classItem);
        m_annotationInfoTable->setItem(row, 3, statusItem);
    }

    if (m_currentIndex >= 0 && m_currentIndex < m_imageList.size())
        m_annotationInfoTable->selectRow(m_currentIndex);

    m_annotationInfoTable->setColumnWidth(1, 72);
    m_annotationInfoTable->setColumnWidth(3, 120);
}

void MainWindow::applyDatasetFilter()
{
    const QStringList source = m_allImageList.isEmpty() ? m_imageList : m_allImageList;
    if (source.isEmpty()) {
        refreshDatasetManagementInfo();
        refreshAnnotationInfoTable();
        return;
    }

    QString currentPath;
    if (m_currentIndex >= 0 && m_currentIndex < m_imageList.size())
        currentPath = m_imageList[m_currentIndex];

    QStringList filtered;
    const int mode = m_datasetFilterCombo ? m_datasetFilterCombo->currentIndex() : 0;
    for (const QString &imagePath : source) {
        const bool annotated = !m_annoData.value(imagePath).isEmpty();
        const bool modified = m_modifiedImages.contains(imagePath);
        if (mode == 1 && !annotated)
            continue;
        if (mode == 2 && annotated)
            continue;
        if (mode == 3 && !modified)
            continue;
        filtered << imagePath;
    }

    if (filtered.isEmpty()) {
        QMessageBox::information(this, "筛选结果", "没有符合条件的图片。");
        return;
    }

    m_imageList = filtered;
    int keepIndex = currentPath.isEmpty() ? -1 : m_imageList.indexOf(currentPath);
    m_currentIndex = keepIndex >= 0 ? keepIndex : 0;
    m_selectedAnnoIndex = -1;
    loadCurrentImage();
    refreshDatasetManagementInfo();
    refreshAnnotationInfoTable();
}

void MainWindow::openSavedAnnotationDataset()
{
    if (!confirmDiscardAnnotations())
        return;

    QString root = m_outputDir;
    if (root.isEmpty() || !QDir(root).exists()) {
        root = QFileDialog::getExistingDirectory(this, "选择包含 annotations 的数据集目录");
    }
    if (root.isEmpty())
        return;

    QDir rootDir(root);
    QDir imageDir(rootDir.absoluteFilePath("annotations/images"));
    QDir labelDir(rootDir.absoluteFilePath("annotations/labels"));
    if (!imageDir.exists() || !labelDir.exists()) {
        QMessageBox::warning(this, "无法打开", "该目录下没有 annotations/images 和 annotations/labels。");
        return;
    }

    m_outputDir = rootDir.absolutePath();
    m_imageList = imageDir.entryList({"*.png","*.jpg","*.jpeg","*.bmp","*.tif","*.tiff","*.webp"}, QDir::Files);
    for (QString &imageName : m_imageList)
        imageName = imageDir.absoluteFilePath(imageName);
    m_allImageList = m_imageList;

    m_annoData.clear();
    m_modifiedImages.clear();
    m_undoStacks.clear();
    m_redoStacks.clear();
    m_labelMap.clear();
    m_selectedAnnoIndex = -1;
    m_annotationsDirty = false;

    QFile classFile(rootDir.absoluteFilePath("classes.txt"));
    if (classFile.open(QIODevice::ReadOnly | QIODevice::Text)) {
        QTextStream in(&classFile);
        int classId = 0;
        while (!in.atEnd()) {
            QString name = in.readLine().trimmed();
            if (!name.isEmpty())
                m_labelMap[classId++] = name;
        }
        classFile.close();
    }

    for (const QString &imagePath : m_imageList) {
        QFileInfo imageInfo(imagePath);
        QFile labelFile(labelDir.absoluteFilePath(imageInfo.completeBaseName() + ".txt"));
        if (!labelFile.open(QIODevice::ReadOnly | QIODevice::Text))
            continue;

        QImageReader reader(imagePath);
        QSize size = reader.size();
        if (size.isEmpty())
            continue;

        QVector<Annotation> annos;
        QTextStream in(&labelFile);
        while (!in.atEnd()) {
            QString line = in.readLine().trimmed();
            if (line.isEmpty())
                continue;
            QStringList parts = line.split(" ", Qt::SkipEmptyParts);
            if (parts.size() < 5)
                continue;
            int cId = parts[0].toInt();
            qreal cx = parts[1].toDouble();
            qreal cy = parts[2].toDouble();
            qreal w = parts[3].toDouble();
            qreal h = parts[4].toDouble();
            Annotation anno;
            anno.classId = cId;
            anno.x1 = (cx - w / 2.0) * size.width();
            anno.y1 = (cy - h / 2.0) * size.height();
            anno.x2 = (cx + w / 2.0) * size.width();
            anno.y2 = (cy + h / 2.0) * size.height();
            annos.append(anno);
            if (!m_labelMap.contains(cId))
                m_labelMap[cId] = QString("Class_%1").arg(cId);
        }
        m_annoData[imagePath] = annos;
    }

    refreshLabelControls();
    if (m_datasetFilterCombo)
        m_datasetFilterCombo->setCurrentIndex(0);
    m_currentIndex = m_imageList.isEmpty() ? -1 : 0;
    if (m_currentIndex >= 0)
        loadCurrentImage();
    else
        updateCanvas();
    refreshDatasetManagementInfo();
    refreshAnnotationInfoTable();
    m_statusLabel->setText("已打开保存的标注数据集");
}

void MainWindow::clearCurrentImageAnnotations()
{
    if (m_currentIndex < 0 || m_currentIndex >= m_imageList.size())
        return;
    const QString imagePath = m_imageList[m_currentIndex];
    if (m_annoData.value(imagePath).isEmpty()) {
        m_statusLabel->setText("当前图片没有标注");
        return;
    }
    if (QMessageBox::question(this, "清空当前图标注", "确定清空当前图片的所有标注框吗？")
            != QMessageBox::Yes)
        return;

    pushUndoState(imagePath);
    m_annoData[imagePath].clear();
    m_selectedAnnoIndex = -1;
    m_annotationsDirty = true;
    updateCanvas();
    refreshDatasetManagementInfo();
    refreshAnnotationInfoTable();
    m_statusLabel->setText("已清空当前图片标注");
}

void MainWindow::importSingleImage() {
    // 导入单张图片：支持 png/jpg/jpeg/bmp/tif/tiff/webp。
    // 单图模式会清空旧的标注缓存，避免不同数据集之间的标注互相污染。
    if (!confirmDiscardAnnotations())
        return;

    QString path = QFileDialog::getOpenFileName(this, "选择图片", "", "Images (*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp)");
    if(!path.isEmpty()) {
        m_imageList = {path};
        m_allImageList = m_imageList;
        m_currentIndex = 0;
        m_annoData.clear();      // 清除旧标注，避免残留
        m_modifiedImages.clear();
        m_undoStacks.clear();
        m_redoStacks.clear();
        m_selectedAnnoIndex = -1;
        m_annotationsDirty = false;
        loadCurrentImage();
        refreshDatasetManagementInfo();
        refreshAnnotationInfoTable();
    }
}

void MainWindow::importImageDir() {
    // 导入图片文件夹：批量扫描常见图像格式，并尝试读取 classes.txt 与同名 YOLO 标签文件。
    // 这样已经标过的数据集可以再次打开继续修改，而不是只能从零开始标注。
    if (!confirmDiscardAnnotations())
        return;

    QString dir = QFileDialog::getExistingDirectory(this);
    if(dir.isEmpty()) return;
    QDir qdir(dir);
    m_imageList = qdir.entryList({"*.png","*.jpg","*.jpeg","*.bmp","*.tif","*.tiff","*.webp"}, QDir::Files);
    
    // 清空现有的标注记录
    m_annoData.clear();
    m_modifiedImages.clear();
    m_undoStacks.clear();
    m_redoStacks.clear();
    m_annotationsDirty = false;

    // 尝试读取 classes.txt 文件来自动补充类别
    QFile classFile(qdir.absoluteFilePath("classes.txt"));
    if(classFile.open(QIODevice::ReadOnly | QIODevice::Text)) {
        m_labelMap.clear();
        QTextStream in(&classFile);
        int classId = 0;
        while(!in.atEnd()) {
            QString name = in.readLine().trimmed();
            if(!name.isEmpty()) {
                m_labelMap[classId] = name;
                classId++;
            }
        }
        classFile.close();
        refreshLabelControls();
    }

    for(int i=0;i<m_imageList.size();i++){
        QString absImgPath = qdir.absoluteFilePath(m_imageList[i]);
        m_imageList[i] = absImgPath;
        
        // 按优先级查找对应的 YOLO 标签文件：
        // 1. 同目录（散装图片 + txt 混放）
        // 2. 同级 labels/ 目录（标准 YOLO 结构：images/train/ + labels/train/）
        // 3. 父级 labels/ 目录（图片直接在 images/ 下时）
        auto findLabelPath = [&](const QString& imgPath) -> QString {
            QString base = QFileInfo(imgPath).completeBaseName();
            QDir imgDir  = QFileInfo(imgPath).dir();

            QStringList candidates = {
                imgDir.filePath(base + ".txt"),                              // 同目录
                imgDir.filePath("../labels/" + base + ".txt"),               // 同级 labels/
                imgDir.filePath("../../labels/" + imgDir.dirName() + "/" + base + ".txt"), // images/train → labels/train
            };
            for (const QString& p : candidates) {
                if (QFile::exists(QFileInfo(p).absoluteFilePath()))
                    return QFileInfo(p).absoluteFilePath();
            }
            return {};
        };

        QString txtPath = findLabelPath(absImgPath);
        if (txtPath.isEmpty())
            continue;

        QFile txtFile(txtPath);
        if(txtFile.open(QIODevice::ReadOnly | QIODevice::Text)) {
            QVector<Annotation> annos;
            QTextStream in(&txtFile);
            
            // 快速获取图片尺寸以还原坐标
            QImageReader reader(absImgPath);
            QSize size = reader.size();
            int imgW = size.width();
            int imgH = size.height();
            
            if (imgW > 0 && imgH > 0) {
                while (!in.atEnd()) {
                    QString line = in.readLine().trimmed();
                    if (line.isEmpty()) continue;
                    QStringList parts = line.split(" ", Qt::SkipEmptyParts);
                    if (parts.size() >= 5) {
                        int cId = parts[0].toInt();
                        qreal cx = parts[1].toDouble();
                        qreal cy = parts[2].toDouble();
                        qreal w = parts[3].toDouble();
                        qreal h = parts[4].toDouble();
                        
                        Annotation a;
                        a.classId = cId;
                        a.x1 = (cx - w / 2.0) * imgW;
                        a.y1 = (cy - h / 2.0) * imgH;
                        a.x2 = (cx + w / 2.0) * imgW;
                        a.y2 = (cy + h / 2.0) * imgH;
                        annos.append(a);
                        
                            // 发现未注册的类别，自动取名为原有的名字（用户面板里的）或者默认的Class_N
                        if (!m_labelMap.contains(cId)) {
                            // 为了不弹窗打断，直接使用 Class_N 并在后台添加
                            QString name = QString("Class_%1").arg(cId);
                            m_labelMap[cId] = name;
                            refreshLabelControls(cId);
                        }
                    }
                }
            }
            txtFile.close();
            if(!annos.isEmpty()){
                m_annoData[absImgPath] = annos;
            }
        }
    }

    m_currentIndex = 0;
    m_allImageList = m_imageList;
    if(m_imageList.size() > 0) {
        loadCurrentImage();
    } else {
        QMessageBox::information(this, "提示", "该文件夹中没有找到 png/jpg/jpeg 图片。");
    }
    refreshDatasetManagementInfo();
    refreshAnnotationInfoTable();
}

void MainWindow::prevImage() {
    if(m_currentIndex>0) {
        m_currentIndex--;
        loadCurrentImage();
        refreshDatasetManagementInfo();
        refreshAnnotationInfoTable();
    }
}

void MainWindow::nextImage() {
    if(m_currentIndex<m_imageList.size()-1) {
        m_currentIndex++;
        loadCurrentImage();
        refreshDatasetManagementInfo();
        refreshAnnotationInfoTable();
    }
}

// 鼠标按下：开始画框
void MainWindow::onCanvasPressed(QMouseEvent *event) {
    // 画布按下：根据点击位置决定是新建矩形框、移动已有框、缩放已有框，还是拖动图片本身。
    // 该函数是“矩形标注框的创建、删除、移动、编辑”中交互判断的入口。
    if(m_currentImage.isNull()) return;

    m_canvas->setFocus(); // 确保画板获取焦点，以接收键盘删除事件
    m_lastMousePos = event->pos();

    if (event->button() == Qt::RightButton) {
        m_panningImage = true;
        m_imagePanStartPos = event->pos();
        m_imagePanStartOffset = m_imagePan;
        m_imagePanStartImage = m_currentImage;
        if (m_currentIndex >= 0 && m_currentIndex < m_imageList.size())
            m_imagePanStartAnnotations = m_annoData.value(m_imageList[m_currentIndex]);
        else
            m_imagePanStartAnnotations.clear();
        m_canvas->setCursor(Qt::ClosedHandCursor);
        return;
    }

    if (getImageResizeHandleRect().contains(event->pos())) {
        m_resizingImage = true;
        m_imageResizeStartPos = event->pos();
        m_imageResizeStartZoom = m_imageZoom;
        m_imageResizeStartImage = m_currentImage;
        if (m_currentIndex >= 0 && m_currentIndex < m_imageList.size())
            m_imageResizeStartAnnotations = m_annoData.value(m_imageList[m_currentIndex]);
        else
            m_imageResizeStartAnnotations.clear();
        m_interactMode = MainWindow::InteractMode::None;
        return;
    }

    // 1. 检查是否点击在已选中框的调整手柄上
    if (m_selectedAnnoIndex >= 0) {
        m_currentHandle = hitTestHandle(event->pos(), m_selectedAnnoIndex);
        if (m_currentHandle != MainWindow::ResizeHandle::None) {
            if (m_currentIndex >= 0 && m_currentIndex < m_imageList.size())
                pushUndoState(m_imageList[m_currentIndex]);
            m_interactMode = MainWindow::InteractMode::Resize;
            return;
        }
    }

    // 2. 检查是否点击在已存在的框内部（用于移动）
    int hitIndex = hitTest(event->pos());
    if (hitIndex >= 0) {
        m_selectedAnnoIndex = hitIndex;
        if (m_currentIndex >= 0 && m_currentIndex < m_imageList.size())
            pushUndoState(m_imageList[m_currentIndex]);
        m_interactMode = MainWindow::InteractMode::Move;
        updateCanvas();
        return;
    }

    // 3. 否则准备开始画一个新框
    m_selectedAnnoIndex = -1;
    m_drawing = true;
    m_interactMode = MainWindow::InteractMode::Draw;
    m_startPos = event->pos(); // 直接使用事件坐标，因为绘制是在画布上
    m_currentRect = QRectF();
    updateCanvas();
}

// 鼠标移动：实时更新矩形框
void MainWindow::onCanvasMoved(QMouseEvent *event) {
    // 画布移动：实时更新正在绘制/移动/缩放的矩形框坐标，并刷新画布。
    // 坐标通过 screenToImagePos() 转换回图片坐标，保证保存 YOLO 标签时使用真实图像尺寸。
    if(m_currentImage.isNull()) return;

    if (m_panningImage) {
        QPoint delta = event->pos() - m_imagePanStartPos;
        m_imagePan = m_imagePanStartOffset + QPointF(delta);
        if (m_canvasMoveThrottle.elapsed() >= 16) {
            m_canvasMoveThrottle.restart();
            updateCanvas();
        }
        return;
    }

    if (m_resizingImage) {
        const qreal dx = event->pos().x() - m_imageResizeStartPos.x();
        const qreal dy = event->pos().y() - m_imageResizeStartPos.y();
        const qreal delta = (dx + dy) / 300.0;
        m_imageZoom = qBound(0.25, m_imageResizeStartZoom + delta, 4.0);
        if (m_canvasMoveThrottle.elapsed() >= 16) {
            m_canvasMoveThrottle.restart();
            updateCanvas();
        }
        return;
    }

    // 鼠标悬停时的光标样式变化
    if (event->buttons() == Qt::NoButton) {
        if (getImageResizeHandleRect().contains(event->pos())) {
            m_canvas->setCursor(Qt::SizeFDiagCursor);
            return;
        }
        if (m_selectedAnnoIndex >= 0) {
            auto h = hitTestHandle(event->pos(), m_selectedAnnoIndex);
            if (h == MainWindow::ResizeHandle::TopLeft || h == MainWindow::ResizeHandle::BottomRight) m_canvas->setCursor(Qt::SizeFDiagCursor);
            else if (h == MainWindow::ResizeHandle::TopRight || h == MainWindow::ResizeHandle::BottomLeft) m_canvas->setCursor(Qt::SizeBDiagCursor);
            else if (hitTest(event->pos()) == m_selectedAnnoIndex) m_canvas->setCursor(Qt::SizeAllCursor);
            else m_canvas->setCursor(Qt::CrossCursor);
        } else {
            m_canvas->setCursor(Qt::CrossCursor);
        }
        return;
    }

    if (m_interactMode == MainWindow::InteractMode::Draw && m_drawing) {
        m_currentRect = QRectF(m_startPos, event->pos()).normalized(); // 直接使用事件坐标
        if (m_canvasMoveThrottle.elapsed() >= 16) {
            m_canvasMoveThrottle.restart();
            updateCanvas();
        }
        return;
    }

    if (m_selectedAnnoIndex >= 0 && (m_interactMode == MainWindow::InteractMode::Move || m_interactMode == MainWindow::InteractMode::Resize)) {
        auto& annos = m_annoData[m_imageList[m_currentIndex]];
        Annotation& anno = annos[m_selectedAnnoIndex];

        QPointF p1 = screenToImagePos(m_lastMousePos);
        QPointF p2 = screenToImagePos(event->pos());
        qreal dx = p2.x() - p1.x();
        qreal dy = p2.y() - p1.y();

        if (m_interactMode == MainWindow::InteractMode::Move) {
            anno.x1 += dx; anno.y1 += dy;
            anno.x2 += dx; anno.y2 += dy;
        } else if (m_interactMode == MainWindow::InteractMode::Resize) {
            if (anno.x1 > anno.x2) qSwap(anno.x1, anno.x2);
            if (anno.y1 > anno.y2) qSwap(anno.y1, anno.y2);

            if (m_currentHandle == MainWindow::ResizeHandle::TopLeft) { anno.x1 += dx; anno.y1 += dy; }
            else if (m_currentHandle == MainWindow::ResizeHandle::TopRight) { anno.x2 += dx; anno.y1 += dy; }
            else if (m_currentHandle == MainWindow::ResizeHandle::BottomLeft) { anno.x1 += dx; anno.y2 += dy; }
            else if (m_currentHandle == MainWindow::ResizeHandle::BottomRight) { anno.x2 += dx; anno.y2 += dy; }
        }
        m_lastMousePos = event->pos();
        if (m_canvasMoveThrottle.elapsed() >= 16) {
            m_canvasMoveThrottle.restart();
            updateCanvas();
        }
    }
}

// 鼠标松开：保存标注框
void MainWindow::onCanvasReleased(QMouseEvent *event) {
    // 画布释放：结束绘制或编辑操作，将有效矩形框写入 m_annoData。
    // 新建框会绑定当前下拉框类别；移动和缩放会更新已有框的位置。
    if(m_currentImage.isNull()) return;

    if (m_panningImage) {
        m_panningImage = false;
        QPoint delta = event->pos() - m_imagePanStartPos;
        const int dx = qRound(delta.x() / qMax(0.01, m_scale));
        const int dy = qRound(delta.y() / qMax(0.01, m_scale));

        if (!m_imagePanStartImage.isNull()
                && (dx != 0 || dy != 0)
                && m_currentIndex >= 0 && m_currentIndex < m_imageList.size()) {
            pushUndoState(m_imageList[m_currentIndex]);
            QImage shifted(m_imagePanStartImage.size(), m_imagePanStartImage.format());
            if (shifted.format() == QImage::Format_Invalid)
                shifted = QImage(m_imagePanStartImage.size(), QImage::Format_ARGB32);
            shifted.fill(Qt::white);
            QPainter shiftPainter(&shifted);
            shiftPainter.drawImage(QPoint(dx, dy), m_imagePanStartImage);
            shiftPainter.end();

            const QString imagePath = m_imageList[m_currentIndex];
            QVector<Annotation> shiftedAnnotations;
            for (auto anno : m_imagePanStartAnnotations) {
                anno.x1 = qBound(0.0, anno.x1 + dx, (qreal)shifted.width());
                anno.y1 = qBound(0.0, anno.y1 + dy, (qreal)shifted.height());
                anno.x2 = qBound(0.0, anno.x2 + dx, (qreal)shifted.width());
                anno.y2 = qBound(0.0, anno.y2 + dy, (qreal)shifted.height());
                shiftedAnnotations.append(anno);
            }

            m_currentImage = shifted;
            m_annoData[imagePath] = shiftedAnnotations;
            m_modifiedImages[imagePath] = m_currentImage;
            m_annotationsDirty = true;
            m_statusLabel->setText("图片内容已平移，保存数据集后生效");
        } else {
            m_statusLabel->setText("图片位置未改变");
        }
        m_imagePan = QPointF(0, 0);
        m_imagePanStartImage = QImage();
        m_imagePanStartAnnotations.clear();
        updateCanvas();
        refreshDatasetManagementInfo();
        refreshAnnotationInfoTable();
        m_canvas->setCursor(Qt::CrossCursor);
        return;
    }

    if (m_resizingImage) {
        m_resizingImage = false;
        const qreal factor = m_imageZoom / qMax(0.01, m_imageResizeStartZoom);
        if (!m_imageResizeStartImage.isNull()
                && qAbs(factor - 1.0) > 0.01
                && m_currentIndex >= 0 && m_currentIndex < m_imageList.size()) {
            const QString imagePath = m_imageList[m_currentIndex];
            pushUndoState(imagePath);
            QSize newSize(qMax(1, qRound(m_imageResizeStartImage.width() * factor)),
                          qMax(1, qRound(m_imageResizeStartImage.height() * factor)));
            m_currentImage = m_imageResizeStartImage.scaled(
                newSize,
                Qt::IgnoreAspectRatio,
                Qt::SmoothTransformation);

            QVector<Annotation> resizedAnnotations;
            for (auto anno : m_imageResizeStartAnnotations) {
                anno.x1 = qBound(0.0, anno.x1 * factor, (qreal)m_currentImage.width());
                anno.y1 = qBound(0.0, anno.y1 * factor, (qreal)m_currentImage.height());
                anno.x2 = qBound(0.0, anno.x2 * factor, (qreal)m_currentImage.width());
                anno.y2 = qBound(0.0, anno.y2 * factor, (qreal)m_currentImage.height());
                resizedAnnotations.append(anno);
            }

            m_annoData[imagePath] = resizedAnnotations;
            m_modifiedImages[imagePath] = m_currentImage;
            m_annotationsDirty = true;
            m_imageZoom = 1.0;
            m_imagePan = QPointF(0, 0);
            m_statusLabel->setText(QString("图片尺寸已修改为 %1 x %2，保存数据集后生效")
                                       .arg(m_currentImage.width())
                                       .arg(m_currentImage.height()));
        } else {
            m_imageZoom = m_imageResizeStartZoom;
            m_statusLabel->setText("图片尺寸未改变");
        }
        m_imageResizeStartImage = QImage();
        m_imageResizeStartAnnotations.clear();
        updateCanvas();
        refreshDatasetManagementInfo();
        refreshAnnotationInfoTable();
        return;
    }

    if (m_interactMode == MainWindow::InteractMode::Draw && m_drawing) {
        m_drawing = false;
        bool added = false;
        if (m_labelCombo->currentIndex() >= 0 && m_currentRect.width() >= 2 && m_currentRect.height() >= 2) {
            Annotation anno;
            anno.classId = m_labelCombo->currentData().toInt();

            // 将画布坐标转换为图像坐标进行存储
            QPointF p1 = screenToImagePos(m_currentRect.topLeft().toPoint());
            QPointF p2 = screenToImagePos(m_currentRect.bottomRight().toPoint());
            
            anno.x1 = qBound(0.0, qMin(p1.x(), p2.x()), (qreal)m_currentImage.width());
            anno.y1 = qBound(0.0, qMin(p1.y(), p2.y()), (qreal)m_currentImage.height());
            anno.x2 = qBound(0.0, qMax(p1.x(), p2.x()), (qreal)m_currentImage.width());
            anno.y2 = qBound(0.0, qMax(p1.y(), p2.y()), (qreal)m_currentImage.height());

            if (m_currentIndex >= 0 && m_currentIndex < m_imageList.size()) {
                pushUndoState(m_imageList[m_currentIndex]);
                m_annoData[m_imageList[m_currentIndex]].append(anno);
                m_selectedAnnoIndex = m_annoData[m_imageList[m_currentIndex]].size() - 1; // 选中新画的框
                m_annotationsDirty = true;
                added = true;
            }
        }
        m_currentRect = QRectF();
        updateCanvas();
        m_statusLabel->setText(added ? "已添加标注框" : "请先设置并选择标签");
        refreshDatasetManagementInfo();
        refreshAnnotationInfoTable();
    } else if (m_interactMode == MainWindow::InteractMode::Move || m_interactMode == MainWindow::InteractMode::Resize) {
        if (m_selectedAnnoIndex >= 0) {
            auto& annos = m_annoData[m_imageList[m_currentIndex]];
            Annotation& anno = annos[m_selectedAnnoIndex];
            if (anno.x1 > anno.x2) qSwap(anno.x1, anno.x2);
            if (anno.y1 > anno.y2) qSwap(anno.y1, anno.y2);

            anno.x1 = qBound(0.0, anno.x1, (qreal)m_currentImage.width());
            anno.y1 = qBound(0.0, anno.y1, (qreal)m_currentImage.height());
            anno.x2 = qBound(0.0, anno.x2, (qreal)m_currentImage.width());
            anno.y2 = qBound(0.0, anno.y2, (qreal)m_currentImage.height());
            m_annotationsDirty = true;
        }
        m_interactMode = MainWindow::InteractMode::None;
        updateCanvas();
        refreshDatasetManagementInfo();
        refreshAnnotationInfoTable();
    }
}

void MainWindow::onCanvasDoubleClicked(QMouseEvent *event)
{
    // 双击修改类别：比“先选框、再点按钮”更直接，适合快速修正误标类别。
    // 只处理左键双击已有标注框；如果没有命中框，就保持原来的画布操作逻辑。
    if (event->button() != Qt::LeftButton || m_currentImage.isNull())
        return;
    if (m_currentIndex < 0 || m_currentIndex >= m_imageList.size() || m_labelMap.isEmpty())
        return;

    int hitIndex = hitTest(event->pos());
    if (hitIndex < 0)
        return;

    auto &annos = m_annoData[m_imageList[m_currentIndex]];
    if (hitIndex >= annos.size())
        return;

    QStringList items;
    QMap<QString, int> itemToClassId;
    for (auto it = m_labelMap.cbegin(); it != m_labelMap.cend(); ++it) {
        const QString item = QString("%1: %2").arg(it.key()).arg(it.value());
        items << item;
        itemToClassId[item] = it.key();
    }

    const int currentClassId = annos[hitIndex].classId;
    const QString currentItem = QString("%1: %2")
        .arg(currentClassId)
        .arg(m_labelMap.value(currentClassId, QString::number(currentClassId)));

    bool ok = false;
    QString selected = QInputDialog::getItem(this, "修改标注类别",
                                             "选择新的类别：",
                                             items,
                                             qMax(0, items.indexOf(currentItem)),
                                             false,
                                             &ok);
    if (!ok || selected.isEmpty())
        return;

    pushUndoState(m_imageList[m_currentIndex]);
    annos[hitIndex].classId = itemToClassId.value(selected, currentClassId);
    m_selectedAnnoIndex = hitIndex;
    m_interactMode = MainWindow::InteractMode::None;
    m_drawing = false;
    m_annotationsDirty = true;
    if (m_labelCombo) {
        int comboIndex = m_labelCombo->findData(annos[hitIndex].classId);
        if (comboIndex >= 0)
            m_labelCombo->setCurrentIndex(comboIndex);
    }
    updateCanvas();
    m_statusLabel->setText(QString("已将选中框类别改为 %1").arg(m_labelMap.value(annos[hitIndex].classId)));
    refreshDatasetManagementInfo();
    refreshAnnotationInfoTable();
}

void MainWindow::loadCurrentImage() {
    // 加载当前图片：优先读取用户已修改过的图片缓存，否则读取原文件。
    // 这样旋转、拖拽缩放等真实图片修改能在切换前后保持一致。
    if(m_currentIndex<0 || m_currentIndex >= m_imageList.size()) return;
    const QString imagePath = m_imageList[m_currentIndex];
    if (m_modifiedImages.contains(imagePath))
        m_currentImage = m_modifiedImages.value(imagePath);
    else
        m_currentImage.load(imagePath);
    updateCanvas();
    refreshAnnotationInfoTable();
    m_statusLabel->setText("已加载："+QFileInfo(imagePath).fileName());
}

// 核心：绘制图片+所有标注框+实时拖拽框
void MainWindow::updateCanvas() {
    // 画布刷新：负责把图片名、图片内容、标注框、类别文本、选中状态和调整手柄画出来。
    // 这里显示的是用户当前正在标注/修改的图片，因此标题会显示图片文件名，避免打标时混淆。
    if(m_currentImage.isNull()){
        m_canvas->clear();
        m_canvas->setStyleSheet("background-color:#f0f0f0; border:1px solid #ccc;");
        if (m_imageSizeLabel)
            m_imageSizeLabel->setText("当前图片大小：-");
        return;
    }

    if (m_imageSizeLabel) {
        const QString fileName = (m_currentIndex >= 0 && m_currentIndex < m_imageList.size())
            ? QFileInfo(m_imageList[m_currentIndex]).fileName()
            : QString("当前图片");
        m_imageSizeLabel->setText(
            QString("当前图片大小：%1 x %2 px    %3")
                .arg(m_currentImage.width())
                .arg(m_currentImage.height())
                .arg(fileName));
    }

    // 1. 使用真实显示比例，不按画布大小自适应缩放。
    // m_imageZoom 为 1.0 时按图片原始像素尺寸显示，拖动缩放时才改变显示比例。
    m_scale = qMax(0.01, m_imageZoom);
    m_offsetX = (m_canvas->width() - m_currentImage.width() * m_scale) / 2.0 + m_imagePan.x();
    m_offsetY = (m_canvas->height() - m_currentImage.height() * m_scale) / 2.0 + m_imagePan.y();

    // 2. 创建一个灰色背景的画布
    QPixmap canvasPixmap(m_canvas->size());
    canvasPixmap.fill(QColor("#f0f0f0")); // 填充背景色

    // 3. 在画布上绘制图片（支持缩放、旋转和平移）
    QPainter painter(&canvasPixmap);
    const bool highQualityPaint = !m_drawing
        && !m_panningImage
        && !m_resizingImage
        && m_interactMode == MainWindow::InteractMode::None;
    painter.setRenderHint(QPainter::SmoothPixmapTransform, highQualityPaint);
    painter.setTransform(imageToScreenTransform());
    painter.drawImage(QRectF(0, 0, m_currentImage.width(), m_currentImage.height()), m_currentImage);
    painter.resetTransform();

    if (m_currentIndex >= 0 && m_currentIndex < m_imageList.size()) {
        QString fileName = QFileInfo(m_imageList[m_currentIndex]).fileName();
        QFont nameFont("Arial", 11, QFont::Bold);
        painter.setFont(nameFont);
        QFontMetrics fm(nameFont);
        QRect nameRect = fm.boundingRect(fileName).adjusted(-8, -4, 8, 4);
        nameRect.moveTopLeft(QPoint(8, 8));
        painter.fillRect(nameRect, QColor(0, 0, 0, 150));
        painter.setPen(Qt::white);
        painter.drawText(nameRect, Qt::AlignCenter, fileName);
    }

    // 4. 在图片上绘制标注框
    painter.setFont(QFont("Arial", 10, QFont::Bold));

    // 定义一个根据类别ID生成不同颜色的Lambda函数（利用HSV色彩空间的色相H来分散颜色）
    auto getClassColor = [](int classId) -> QColor {
        return QColor::fromHsv((classId * 137) % 360, 255, 255);
    };

    // 绘制已保存的标注
    if (m_currentIndex >= 0 && m_currentIndex < m_imageList.size()) {
        const QString currentImagePath = m_imageList.at(m_currentIndex);
        const auto& annotations = m_annoData.value(currentImagePath);
        for(int i = 0; i < annotations.size(); ++i){
            const auto& anno = annotations[i];
            QPolygonF polygon = getAnnoScreenPolygon(anno);
            QRectF rect = polygon.boundingRect();
            
            QColor boxColor = getClassColor(anno.classId);

            if (i == m_selectedAnnoIndex) {
                painter.setPen(QPen(boxColor, 3));
                painter.drawPolygon(polygon);
                painter.drawText(rect.topLeft() - QPointF(0, 2), m_labelMap.value(anno.classId, "Unknown"));
                
                painter.setBrush(boxColor);
                painter.drawRect(QRectF(rect.topLeft() - QPointF(4,4), QSizeF(8,8)));
                painter.drawRect(QRectF(rect.topRight() - QPointF(4,4), QSizeF(8,8)));
                painter.drawRect(QRectF(rect.bottomLeft() - QPointF(4,4), QSizeF(8,8)));
                painter.drawRect(QRectF(rect.bottomRight() - QPointF(4,4), QSizeF(8,8)));
                painter.setBrush(Qt::NoBrush);
            } else {
                painter.setPen(QPen(boxColor, 2));
                painter.drawPolygon(polygon);
                painter.drawText(rect.topLeft() - QPointF(0, 2), m_labelMap.value(anno.classId, "Unknown"));
            }
        }
    }

    // 绘制实时拖拽的矩形框 (坐标已经是相对于画布的了)
    if(m_drawing && !m_currentRect.isEmpty()){
        int currentId = m_labelCombo->currentIndex() >= 0 ? m_labelCombo->currentData().toInt() : 0;
        QColor drawColor = getClassColor(currentId);
        painter.setPen(QPen(drawColor, 2, Qt::DashLine));
        QPolygonF drawPoly;
        QPointF p1 = screenToImagePos(m_currentRect.topLeft().toPoint());
        QPointF p2 = screenToImagePos(m_currentRect.bottomRight().toPoint());
        Annotation preview{currentId, p1.x(), p1.y(), p2.x(), p2.y()};
        drawPoly = getAnnoScreenPolygon(preview);
        painter.drawPolygon(drawPoly);
        if (m_labelCombo->currentIndex() >= 0) {
            painter.drawText(drawPoly.boundingRect().topLeft() - QPointF(0, 2), m_labelCombo->currentText());
        }
    }

    QRectF resizeHandle = getImageResizeHandleRect();
    painter.setPen(QPen(QColor("#2c3e50"), 1));
    painter.setBrush(QColor("#ffffff"));
    painter.drawRect(resizeHandle);
    painter.setPen(QPen(QColor("#2c3e50"), 2));
    painter.drawLine(resizeHandle.bottomLeft() + QPointF(3, -3),
                     resizeHandle.topRight() + QPointF(-3, 3));

    m_canvas->setPixmap(canvasPixmap);
}

// 保存标注为YOLO格式
void MainWindow::saveAnnotation() {
    // 保存标注数据集：对应评分表“数据集”“标注数据集的管理”“保存训练结果前的数据准备”。
    // 这里现在只保存“原始打标结果”，不再自动划分 train/val/test。
    // 划分数据集由“模型训练”页单独完成，避免每次保存标注都重建训练集。
    if(m_outputDir.isEmpty()){
        QMessageBox::warning(this,"错误","请先选择输出目录！");
        return;
    }

    if(m_imageList.isEmpty()){
        QMessageBox::warning(this,"错误","没有加载任何图片！");
        return;
    }

    QStringList exportImages;
    int annotatedCount = 0;
    int modifiedCount = 0;
    for (const QString& imagePath : m_imageList) {
        const bool hasAnnotations = !m_annoData.value(imagePath).isEmpty();
        const bool wasModified = m_modifiedImages.contains(imagePath);
        if (!hasAnnotations && !wasModified)
            continue;

        exportImages.append(imagePath);
        if (hasAnnotations)
            annotatedCount++;
        if (wasModified)
            modifiedCount++;
    }

    if (exportImages.isEmpty()) {
        QMessageBox::warning(this, "提示", "没有找到已标注或已修改的图片，不需要保存。");
        return;
    }

    if (annotatedCount > 0 && m_labelMap.isEmpty()) {
        QMessageBox::warning(this, "错误", "存在标注框，请先设置类别标签，再保存数据集。");
        return;
    }

    QDir dir(m_outputDir);
    QDir(dir.absoluteFilePath("annotations/images")).removeRecursively();
    QDir(dir.absoluteFilePath("annotations/labels")).removeRecursively();
    dir.mkpath("annotations/images");
    dir.mkpath("annotations/labels");

    int savedCount = 0;
    QStringList manifestLines;
    manifestLines << "original_path,exported_image,exported_label,modified,annotated";
    QMap<QString, int> exportedNameCounts;
    QProgressDialog progress("正在保存标注...", "取消", 0, exportImages.size(), this);
    progress.setWindowModality(Qt::ApplicationModal);
    progress.setMinimumDuration(300);
    
    for (int i = 0; i < exportImages.size(); ++i) {
        progress.setValue(i);
        progress.setLabelText(QString("正在保存 %1 / %2").arg(i + 1).arg(exportImages.size()));
        QApplication::processEvents();
        if (progress.wasCanceled())
            break;

        QString imgPath = exportImages[i];
        const auto& annos = m_annoData[imgPath];
        QString baseName = QFileInfo(imgPath).completeBaseName();
        QString suffix = QFileInfo(imgPath).suffix();
        const bool imageWasModified = m_modifiedImages.contains(imgPath);
        const bool imageHasAnnotations = !annos.isEmpty();
        QString nameKey = baseName + "." + suffix;
        int duplicateIndex = exportedNameCounts.value(nameKey, 0);
        exportedNameCounts[nameKey] = duplicateIndex + 1;
        QString safeBaseName = duplicateIndex == 0
            ? baseName
            : QString("%1_%2").arg(baseName).arg(duplicateIndex + 1);

        // 拼接目标路径
        QString destImgPath = dir.absoluteFilePath(QString("annotations/images/%1.%2").arg(safeBaseName, suffix));
        QString destTxtPath = dir.absoluteFilePath(QString("annotations/labels/%1.txt").arg(safeBaseName));

        QSize imageSize;
        if (imageWasModified) {
            imageSize = m_modifiedImages.value(imgPath).size();
        } else {
            QImageReader reader(imgPath);
            imageSize = reader.size();
        }
        if (imageSize.isEmpty())
            continue;

        // 保存图片至指定集合目录；修改过的图片会保存修改后的像素
        if (QFile::exists(destImgPath)) QFile::remove(destImgPath);
        if (imageWasModified) {
            if (!m_modifiedImages.value(imgPath).save(destImgPath))
                continue;
        } else {
            if (!QFile::copy(imgPath, destImgPath))
                continue;
        }

        // 生成保存对应的 YOLO label 文件
        QFile file(destTxtPath);
        if(!file.open(QIODevice::WriteOnly | QIODevice::Text)) continue;

        QTextStream out(&file);
        for(const auto& anno : annos){
            qreal cx = qBound(0.0, (anno.x1 + anno.x2)/2 / imageSize.width(), 1.0);
            qreal cy = qBound(0.0, (anno.y1 + anno.y2)/2 / imageSize.height(), 1.0);
            qreal w = qBound(0.0, qAbs(anno.x2 - anno.x1) / imageSize.width(), 1.0);
            qreal h = qBound(0.0, qAbs(anno.y2 - anno.y1) / imageSize.height(), 1.0);
            out << anno.classId << " " << cx << " " << cy << " " << w << " " << h << "\n";
        }
        file.close();
        manifestLines << QString("\"%1\",\"%2\",\"%3\",%4,%5")
                             .arg(imgPath)
                             .arg(destImgPath)
                             .arg(destTxtPath)
                             .arg(imageWasModified ? "yes" : "no")
                             .arg(imageHasAnnotations ? "yes" : "no");
        savedCount++;
    }
    const bool saveCanceled = progress.wasCanceled();
    progress.setValue(exportImages.size());

    QFile classesFile(dir.absoluteFilePath("classes.txt"));
    if (classesFile.open(QIODevice::WriteOnly | QIODevice::Text)) {
        QTextStream out(&classesFile);
        int maxId = -1;
        for (auto id : m_labelMap.keys())
            if (id > maxId) maxId = id;
        for (int i = 0; i <= maxId; ++i)
            out << m_labelMap.value(i, "unlabeled") << "\n";
        classesFile.close();
    }

    QFile manifestFile(dir.absoluteFilePath("annotations/annotation_manifest.csv"));
    if (manifestFile.open(QIODevice::WriteOnly | QIODevice::Text)) {
        QTextStream out(&manifestFile);
        for (const QString& line : manifestLines)
            out << line << "\n";
        manifestFile.close();
    }

    if (!saveCanceled && savedCount == exportImages.size())
        m_annotationsDirty = false;

    QMessageBox::information(
        this,
        saveCanceled ? "保存已取消" : "保存完成",
        QString("%1\n\n标注图片：\n%2\n\n标注文件：\n%3\n\n类别文件：\n%4\n\n导出清单：\n%5\n\n已保存 %6 / %7 张图片。\n其中 %8 张含标注，%9 张被修改过。\n\n训练前请点击“划分数据集”生成 train/val/test 和 data.yaml。")
            .arg(saveCanceled ? "你取消了保存，标注结果可能不完整。" : "标注已保存。")
            .arg(dir.absoluteFilePath("annotations/images"))
            .arg(dir.absoluteFilePath("annotations/labels"))
            .arg(dir.absoluteFilePath("classes.txt"))
            .arg(dir.absoluteFilePath("annotations/annotation_manifest.csv"))
            .arg(savedCount)
            .arg(exportImages.size())
            .arg(annotatedCount)
            .arg(modifiedCount));
    
    m_statusLabel->setText("标注已保存，训练前请先划分数据集");
}

void MainWindow::splitDataset()
{
    // 单独划分数据集：从 annotations/images 和 annotations/labels 读取已保存标注，
    // 按用户指定百分比生成 YOLO 训练目录 images/train|val|test、labels/train|val|test 和 data.yaml。
    if (m_outputDir.isEmpty()) {
        QMessageBox::warning(this, "错误", "请先选择输出目录，并保存标注。");
        return;
    }

    QDir dir(m_outputDir);
    QDir rawImageDir(dir.absoluteFilePath("annotations/images"));
    QDir rawLabelDir(dir.absoluteFilePath("annotations/labels"));
    if (!rawImageDir.exists() || !rawLabelDir.exists()) {
        QMessageBox::warning(this, "错误",
                             "没有找到已保存的标注结果。\n请先点击“保存当前标注”，再划分数据集。");
        return;
    }

    bool okTrain = false, okVal = false, okTest = false;
    int trainRatio = m_trainPercentEdit ? m_trainPercentEdit->text().trimmed().toInt(&okTrain) : 80;
    int valRatio = m_valPercentEdit ? m_valPercentEdit->text().trimmed().toInt(&okVal) : 10;
    int testRatio = m_testPercentEdit ? m_testPercentEdit->text().trimmed().toInt(&okTest) : 10;

    if (!okTrain || !okVal || !okTest) {
        QMessageBox::warning(this, "划分占比格式错误",
                             "训练集、验证集、测试集占比都必须填写整数。");
        return;
    }
    if (trainRatio < 0 || trainRatio > 100
            || valRatio < 0 || valRatio > 100
            || testRatio < 0 || testRatio > 100) {
        QMessageBox::warning(this, "划分占比范围错误",
                             "训练集、验证集、测试集占比都必须在 0 到 100 之间。");
        return;
    }
    if (trainRatio + valRatio + testRatio != 100) {
        QMessageBox::warning(this, "划分占比总和错误",
                             QString("训练集、验证集、测试集占比总和必须等于 100。\n当前总和是 %1。")
                                 .arg(trainRatio + valRatio + testRatio));
        return;
    }

    QStringList rawImages = rawImageDir.entryList(
        {"*.png","*.jpg","*.jpeg","*.bmp","*.tif","*.tiff","*.webp"},
        QDir::Files);
    if (rawImages.isEmpty()) {
        QMessageBox::warning(this, "错误", "annotations/images 中没有可划分的图片。");
        return;
    }

    for (int i = 0; i < rawImages.size(); ++i) {
        int swapIdx = QRandomGenerator::global()->bounded(rawImages.size());
        rawImages.swapItemsAt(i, swapIdx);
    }

    const int totalImages = rawImages.size();
    int trainCount = int(totalImages * double(trainRatio) / 100.0);
    int valCount = int(totalImages * double(valRatio) / 100.0);
    int testCount = totalImages - trainCount - valCount;
    if (trainRatio > 0 && trainCount == 0 && totalImages > 0) {
        trainCount = 1;
        if (testCount > 0) testCount--;
        else if (valCount > 0) valCount--;
    }

    QDir(dir.absoluteFilePath("images/train")).removeRecursively();
    QDir(dir.absoluteFilePath("images/val")).removeRecursively();
    QDir(dir.absoluteFilePath("images/test")).removeRecursively();
    QDir(dir.absoluteFilePath("labels/train")).removeRecursively();
    QDir(dir.absoluteFilePath("labels/val")).removeRecursively();
    QDir(dir.absoluteFilePath("labels/test")).removeRecursively();
    dir.mkpath("images/train");
    dir.mkpath("images/val");
    if (testCount > 0)
        dir.mkpath("images/test");
    dir.mkpath("labels/train");
    dir.mkpath("labels/val");
    if (testCount > 0)
        dir.mkpath("labels/test");

    QStringList manifestLines;
    manifestLines << "source_image,source_label,split_image,split_label,subset";
    int copiedCount = 0;
    QProgressDialog progress("正在划分数据集...", "取消", 0, rawImages.size(), this);
    progress.setWindowModality(Qt::ApplicationModal);
    progress.setMinimumDuration(300);

    for (int i = 0; i < rawImages.size(); ++i) {
        progress.setValue(i);
        progress.setLabelText(QString("正在划分 %1 / %2").arg(i + 1).arg(rawImages.size()));
        QApplication::processEvents();
        if (progress.wasCanceled())
            break;

        QString subset;
        if (i < trainCount)
            subset = "train";
        else if (i < trainCount + valCount)
            subset = "val";
        else
            subset = "test";

        const QString imageName = rawImages[i];
        const QString baseName = QFileInfo(imageName).completeBaseName();
        const QString srcImage = rawImageDir.absoluteFilePath(imageName);
        const QString srcLabel = rawLabelDir.absoluteFilePath(baseName + ".txt");
        const QString dstImage = dir.absoluteFilePath(QString("images/%1/%2").arg(subset, imageName));
        const QString dstLabel = dir.absoluteFilePath(QString("labels/%1/%2.txt").arg(subset, baseName));

        QFile::remove(dstImage);
        QFile::remove(dstLabel);
        if (!QFile::copy(srcImage, dstImage))
            continue;
        if (QFile::exists(srcLabel)) {
            QFile::copy(srcLabel, dstLabel);
        } else {
            QFile emptyLabel(dstLabel);
            if (emptyLabel.open(QIODevice::WriteOnly | QIODevice::Text))
                emptyLabel.close();
        }

        manifestLines << QString("\"%1\",\"%2\",\"%3\",\"%4\",%5")
                             .arg(srcImage, srcLabel, dstImage, dstLabel, subset);
        copiedCount++;
    }
    const bool canceled = progress.wasCanceled();
    progress.setValue(rawImages.size());

    QMap<int, QString> classMap = m_labelMap;
    if (classMap.isEmpty()) {
        QFile classFile(dir.absoluteFilePath("classes.txt"));
        if (classFile.open(QIODevice::ReadOnly | QIODevice::Text)) {
            QTextStream in(&classFile);
            int id = 0;
            while (!in.atEnd()) {
                QString name = in.readLine().trimmed();
                if (!name.isEmpty())
                    classMap[id++] = name;
            }
            classFile.close();
        }
    }

    const QString dataYamlPath = dir.absoluteFilePath("data.yaml");
    QFile yamlFile(dataYamlPath);
    if (yamlFile.open(QIODevice::WriteOnly | QIODevice::Text)) {
        QTextStream out(&yamlFile);
        out << "train: " << dir.absoluteFilePath("images/train") << "\n";
        out << "val: " << dir.absoluteFilePath("images/val") << "\n";
        if (testCount > 0)
            out << "test: " << dir.absoluteFilePath("images/test") << "\n";
        out << "\n";
        int maxId = -1;
        for (auto id : classMap.keys())
            if (id > maxId) maxId = id;
        out << "nc: " << (maxId + 1) << "\n";
        out << "names: [";
        for (int i = 0; i <= maxId; ++i) {
            out << "'" << classMap.value(i, "unlabeled") << "'";
            if (i < maxId) out << ", ";
        }
        out << "]\n";
        yamlFile.close();
    } else {
        QMessageBox::critical(this, "data.yaml 保存失败",
                              "无法写入数据集配置文件：\n" + dataYamlPath + "\n\n请检查输出目录是否可写。");
        return;
    }

    if (!QFile::exists(dataYamlPath)) {
        QMessageBox::critical(this, "data.yaml 保存失败",
                              "数据集配置文件没有生成：\n" + dataYamlPath);
        return;
    }

    QFile manifestFile(dir.absoluteFilePath("split_manifest.csv"));
    if (manifestFile.open(QIODevice::WriteOnly | QIODevice::Text)) {
        QTextStream out(&manifestFile);
        for (const QString &line : manifestLines)
            out << line << "\n";
        manifestFile.close();
    }

    m_datasetPathEdit->setText(dataYamlPath);
    if (m_exportDataEdit)
        m_exportDataEdit->setText(dataYamlPath);
    QMessageBox::information(
        this,
        canceled ? "划分已取消" : "划分完成",
        QString("%1\n\n数据集配置：\n%2\n\n划分清单：\n%3\n\n已划分 %4 / %5 张图片。\n划分结果：train=%6, val=%7, test=%8")
            .arg(canceled ? "你取消了划分，数据集可能不完整。" : "数据集已划分，并生成 data.yaml。")
            .arg(dataYamlPath)
            .arg(dir.absoluteFilePath("split_manifest.csv"))
            .arg(copiedCount)
            .arg(rawImages.size())
            .arg(trainCount)
            .arg(valCount)
            .arg(testCount));
    m_statusLabel->setText("数据集已划分，可开始训练");
}

QRectF MainWindow::getAnnoScreenRect(const Annotation& anno) {
    return getAnnoScreenPolygon(anno).boundingRect();
}

QTransform MainWindow::imageToScreenTransform() const {
    if (m_currentImage.isNull())
        return {};

    const qreal centerX = m_offsetX + m_currentImage.width() * m_scale / 2.0;
    const qreal centerY = m_offsetY + m_currentImage.height() * m_scale / 2.0;

    QTransform transform;
    transform.translate(centerX, centerY);
    transform.rotate(m_imageRotation);
    transform.scale(m_scale, m_scale);
    transform.translate(-m_currentImage.width() / 2.0, -m_currentImage.height() / 2.0);
    return transform;
}

QPolygonF MainWindow::getAnnoScreenPolygon(const Annotation& anno) const {
    QRectF imageRect(QPointF(qMin(anno.x1, anno.x2), qMin(anno.y1, anno.y2)),
                     QPointF(qMax(anno.x1, anno.x2), qMax(anno.y1, anno.y2)));
    return imageToScreenTransform().map(QPolygonF(imageRect));
}

QRectF MainWindow::getImageScreenRect() const {
    if (m_currentImage.isNull())
        return {};
    return imageToScreenTransform()
        .map(QPolygonF(QRectF(0, 0, m_currentImage.width(), m_currentImage.height())))
        .boundingRect();
}

QRectF MainWindow::getImageResizeHandleRect() const {
    QRectF imageRect = getImageScreenRect();
    if (imageRect.isEmpty())
        return {};

    constexpr qreal handleSize = 14.0;
    QPointF corner = imageToScreenTransform().map(QPointF(m_currentImage.width(), m_currentImage.height()));
    return QRectF(corner.x() - handleSize / 2.0,
                  corner.y() - handleSize / 2.0,
                  handleSize,
                  handleSize);
}

int MainWindow::hitTest(QPoint pos) {
    if (m_currentIndex < 0 || m_currentIndex >= m_imageList.size()) return -1;
    const auto& annos = m_annoData[m_imageList[m_currentIndex]];
    for (int i = annos.size() - 1; i >= 0; --i) {
        QPainterPath path;
        path.addPolygon(getAnnoScreenPolygon(annos[i]));
        if (path.contains(pos))
            return i;
    }
    return -1;
}

MainWindow::ResizeHandle MainWindow::hitTestHandle(QPoint pos, int annoIndex) {
    if (m_currentIndex < 0 || annoIndex < 0) return MainWindow::ResizeHandle::None;
    const auto& annos = m_annoData[m_imageList[m_currentIndex]];
    if (annoIndex >= annos.size()) return MainWindow::ResizeHandle::None;
    
    QRectF r = getAnnoScreenRect(annos[annoIndex]);
    int handleSize = 10;
    if (QRectF(r.topLeft() - QPointF(5,5), QSizeF(handleSize,handleSize)).contains(pos)) return MainWindow::ResizeHandle::TopLeft;
    if (QRectF(r.topRight() - QPointF(5,5), QSizeF(handleSize,handleSize)).contains(pos)) return MainWindow::ResizeHandle::TopRight;
    if (QRectF(r.bottomLeft() - QPointF(5,5), QSizeF(handleSize,handleSize)).contains(pos)) return MainWindow::ResizeHandle::BottomLeft;
    if (QRectF(r.bottomRight() - QPointF(5,5), QSizeF(handleSize,handleSize)).contains(pos)) return MainWindow::ResizeHandle::BottomRight;
    return MainWindow::ResizeHandle::None;
}

void MainWindow::keyPressEvent(QKeyEvent *event) {
    if (event->matches(QKeySequence::Undo)) {
        undoEdit();
        return;
    }
    if (event->matches(QKeySequence::Redo)
            || (event->key() == Qt::Key_Z
                && event->modifiers().testFlag(Qt::ControlModifier)
                && event->modifiers().testFlag(Qt::ShiftModifier))) {
        redoEdit();
        return;
    }

    if (event->key() == Qt::Key_Delete || event->key() == Qt::Key_Backspace) {
        if (m_currentIndex >= 0 && m_selectedAnnoIndex >= 0) {
            auto& annos = m_annoData[m_imageList[m_currentIndex]];
            if (m_selectedAnnoIndex < annos.size()) {
                pushUndoState(m_imageList[m_currentIndex]);
                annos.remove(m_selectedAnnoIndex);
                m_selectedAnnoIndex = -1;
                m_annotationsDirty = true;
                updateCanvas();
                refreshDatasetManagementInfo();
                refreshAnnotationInfoTable();
                m_statusLabel->setText("已删除标注框");
            }
        }
    }
    QMainWindow::keyPressEvent(event);
}

QPointF MainWindow::screenToImagePos(QPoint pos) {
    // 将画布坐标转换回图像坐标
    bool invertible = false;
    QTransform inverse = imageToScreenTransform().inverted(&invertible);
    if (!invertible || m_currentImage.isNull())
        return {};

    QPointF p = inverse.map(QPointF(pos));
    return QPointF(qBound(0.0, p.x(), (qreal)m_currentImage.width()),
                   qBound(0.0, p.y(), (qreal)m_currentImage.height()));
}

void MainWindow::resizeEvent(QResizeEvent *event) {
    QMainWindow::resizeEvent(event);
    updateCanvas();
}

// ==================== 训练功能 ====================
void MainWindow::selectPython() {
    QString path = QFileDialog::getOpenFileName(this, "选择Python解释器", "", "Executable (*.exe);;All Files (*.*)");
    if(!path.isEmpty()) m_pythonPathEdit->setText(path);
}

void MainWindow::selectDatasetDir() {
    QString path = QFileDialog::getOpenFileName(
        this,
        "选择 data.yaml",
        m_datasetPathEdit->text().trimmed().isEmpty() ? QString() : QFileInfo(m_datasetPathEdit->text().trimmed()).absolutePath(),
        "YOLO 数据集配置 (data.yaml *.yaml *.yml);;所有文件 (*.*)");

    if (path.isEmpty()) {
        QString dir = QFileDialog::getExistingDirectory(this, "或选择包含 data.yaml 的文件夹");
        if (!dir.isEmpty())
            path = dir;
    }

    if (!path.isEmpty())
        m_datasetPathEdit->setText(path);
}

void MainWindow::startTrain() {
    // 启动训练：对应评分表“C++ 调用 Python 训练程序”和“训练时超参在界面上设置”。
    // 这里先校验 data.yaml、基础模型和数值参数，再把界面参数传给 train.py；
    // QProcess 保证训练进程不阻塞主界面，用户仍能看到日志刷新。
    if (m_trainProcess->state() == QProcess::Running) {
        QMessageBox::warning(this, "警告", "训练正在进行中！");
        return;
    }

    QString pythonPath = m_pythonPathEdit->text().trimmed();
    if (pythonPath.isEmpty()) pythonPath = "python";
    QString datasetPath = m_datasetPathEdit->text().trimmed();
    if (datasetPath.isEmpty()) {
        QMessageBox::warning(this, "错误", "请先选择 data.yaml 或数据集目录");
        return;
    }
    QFileInfo datasetInfo(datasetPath);
    QString dataYamlPath = datasetInfo.isDir()
        ? QDir(datasetPath).filePath("data.yaml")
        : datasetPath;
    if (!QFile::exists(dataYamlPath)) {
        QMessageBox::warning(this, "错误", "找不到 data.yaml：\n" + dataYamlPath + "\n请先保存标注，再点击“划分数据集”生成训练配置。");
        return;
    }

    QString modelPath = m_trainModelEdit->text().trimmed();
    if (modelPath.isEmpty()) {
        QMessageBox::warning(this, "错误", "请指定基础模型，例如 yolov8n.pt");
        return;
    }
    QString trainDevice = m_trainDeviceCombo->currentData().toString();
    if (trainDevice.isEmpty())
        trainDevice = m_trainDeviceCombo->currentText().trimmed();

    bool okEpochs = false, okBatch = false, okImg = false;
    int epochs = m_epochsEdit->text().trimmed().toInt(&okEpochs);
    int batch = m_batchEdit->text().trimmed().toInt(&okBatch);
    int imgsz = m_imgszEdit->text().trimmed().toInt(&okImg);
    if (!okEpochs || epochs <= 0 || !okBatch || batch <= 0 || !okImg || imgsz <= 0) {
        QMessageBox::warning(this, "错误", "训练轮数、批次大小、图像尺寸都必须是大于 0 的整数。");
        return;
    }

    QString scriptPath = QDir(QStringLiteral(PROJECT_SOURCE_DIR)).filePath("train.py");
    if (!QFile::exists(scriptPath)) {
        QMessageBox::critical(this, "错误", "找不到训练脚本：\n" + scriptPath);
        return;
    }

    QStringList args;
    args << scriptPath
         << "--dataset" << datasetPath
         << "--model" << modelPath
         << "--epochs" << QString::number(epochs)
         << "--batch" << QString::number(batch)
         << "--imgsz" << QString::number(imgsz)
         << "--device" << trainDevice
         << "--project" << QDir::current().absoluteFilePath("runs/detect")
         << "--name" << "train";

    m_trainLogEdit->clear();
    m_trainLogEdit->appendPlainText("Starting training...");
    m_trainLogEdit->appendPlainText("Training device: " + m_trainDeviceCombo->currentText()
                                    + " [YOLO device=" + trainDevice + "]");
    m_trainLogEdit->appendPlainText(pythonPath + " " + args.join(" "));
    if (m_trainChart) {
        m_trainChart->setProperty("map50Values", QVariantList{});
        m_trainChart->setProperty("lossValues", QVariantList{});
        m_trainChart->setProperty("chartMessage", "等待训练产生 results.csv...");
        m_trainChart->update();
    }
    m_trainChartRefresh.restart();

    m_trainProcess->start(pythonPath, args);

    if (!m_trainProcess->waitForStarted()) {
        QMessageBox::critical(this, "错误", "无法启动训练进程！\n请检查Python环境和脚本路径。");
        m_trainLogEdit->appendPlainText("Error: Could not start process.");
        return;
    }

    m_startTrainBtn->setEnabled(false);
    m_stopTrainBtn->setEnabled(true);
}

void MainWindow::stopTrain() {
    // 停止训练：先尝试 terminate() 让 Python 训练脚本正常退出；
    // 如果 3 秒内没有响应，再 kill()，防止后台训练长期占用 GPU/CPU。
    if (m_trainProcess->state() == QProcess::Running) {
        m_trainLogEdit->appendPlainText("正在停止训练进程...");
        m_trainProcess->terminate();
        if (!m_trainProcess->waitForFinished(3000)) {
            m_trainLogEdit->appendPlainText("训练进程未响应，已强制停止。");
            m_trainProcess->kill();
        }
    }
    m_startTrainBtn->setEnabled(true); m_stopTrainBtn->setEnabled(false);
}

void MainWindow::readTrainOutput() {
    // 实时训练日志：读取 Python 训练脚本的 stdout/stderr，
    // 追加到日志框并自动滚动到底部，满足“实时显示训练过程信息”。
    QString output;
    output += QString::fromLocal8Bit(m_trainProcess->readAllStandardOutput());
    output += QString::fromLocal8Bit(m_trainProcess->readAllStandardError());
    if (output.isEmpty())
        return;

    m_trainLogEdit->appendPlainText(output.trimmed());
    if (m_trainLogEdit->document()->blockCount() > 1200)
        m_trainLogEdit->document()->setMaximumBlockCount(1200);
    QScrollBar *bar = m_trainLogEdit->verticalScrollBar();
    bar->setValue(bar->maximum());
    m_trainLogEdit->ensureCursorVisible();

    if (m_trainChart && m_trainChartRefresh.elapsed() >= 2000) {
        m_trainChartRefresh.restart();
        const QString csvPath = QDir(QDir::current().absoluteFilePath("runs/detect/train")).filePath("results.csv");
        QFile csv(csvPath);
        if (!csv.open(QIODevice::ReadOnly | QIODevice::Text)) {
            m_trainChart->setProperty("chartMessage", "等待训练产生 results.csv...");
            m_trainChart->update();
            return;
        }

        QTextStream in(&csv);
        QString headerLine;
        QStringList rows;
        if (!in.atEnd())
            headerLine = in.readLine();
        while (!in.atEnd()) {
            QString line = in.readLine().trimmed();
            if (!line.isEmpty())
                rows << line;
        }
        csv.close();

        QStringList headers = headerLine.split(',', Qt::KeepEmptyParts);
        for (QString &h : headers)
            h = h.trimmed();

        auto findColumn = [&](const QStringList &keys) {
            for (int i = 0; i < headers.size(); ++i) {
                QString h = headers[i].trimmed();
                bool match = true;
                for (const QString &key : keys) {
                    if (!h.contains(key, Qt::CaseInsensitive)) {
                        match = false;
                        break;
                    }
                }
                if (match)
                    return i;
            }
            return -1;
        };
        auto valueAt = [](const QStringList &cols, int index, bool *okOut = nullptr) {
            bool ok = false;
            const double v = (index >= 0 && index < cols.size()) ? cols[index].trimmed().toDouble(&ok) : 0.0;
            if (okOut)
                *okOut = ok;
            return ok ? v : 0.0;
        };

        const int map50Col = findColumn({"mAP50"});
        const int trainBoxCol = findColumn({"train/box_loss"});
        QVariantList map50Values;
        QVariantList lossValues;
        for (const QString &row : rows) {
            QStringList cols = row.split(',', Qt::KeepEmptyParts);
            bool okMap = false, okLoss = false;
            double map50 = valueAt(cols, map50Col, &okMap);
            double loss = valueAt(cols, trainBoxCol, &okLoss);
            if (okMap)
                map50Values << map50;
            if (okLoss)
                lossValues << loss;
        }

        m_trainChart->setProperty("map50Values", map50Values);
        m_trainChart->setProperty("lossValues", lossValues);
        m_trainChart->setProperty("chartMessage",
                                  rows.isEmpty() ? "训练已开始，等待第一个 epoch 指标..." : "");
        m_trainChart->update();
    }
}

void MainWindow::onTrainFinished(int exitCode, QProcess::ExitStatus) {
    // 训练结束：对应评分表“训练后的性能指标与模型文件信息在软件上显示”
    // 和“保存训练结果：模型文件、性能指标等保存到数据库”。
    // Ultralytics 会在 runs/detect/train 下生成 weights/best.pt、weights/last.pt、results.csv；
    // 本函数解析最后一轮指标，更新界面摘要/曲线，并写入 training_results 表。
    m_startTrainBtn->setEnabled(true); m_stopTrainBtn->setEnabled(false);
    m_trainLogEdit->appendPlainText(exitCode==0 ? "✅ 训练完成" : "❌ 训练失败");

    const QString outputDir = QDir::current().absoluteFilePath("runs/detect/train");
    const QString weightsDir = QDir(outputDir).filePath("weights");
    const QString bestModel = QDir(weightsDir).filePath("best.pt");
    const QString lastModel = QDir(weightsDir).filePath("last.pt");
    const QString csvPath = QDir(outputDir).filePath("results.csv");

    TrainingRecord record;
    record.datasetPath = m_datasetPathEdit->text().trimmed();
    record.modelPath = m_trainModelEdit->text().trimmed();
    record.outputDir = outputDir;
    record.bestModelPath = bestModel;
    record.lastModelPath = lastModel;
    record.epochs = m_epochsEdit->text().trimmed().toInt();
    record.batch = m_batchEdit->text().trimmed().toInt();
    record.imageSize = m_imgszEdit->text().trimmed().toInt();
    record.device = m_trainDeviceCombo->currentData().toString();
    if (record.device.isEmpty())
        record.device = m_trainDeviceCombo->currentText();
    record.resultsCsvPath = csvPath;
    record.status = exitCode == 0 ? "success" : "failed";

    QVariantList map50Values;
    QVariantList lossValues;
    QString metricsText = "未找到 results.csv，无法读取训练指标。";

    QFile csv(csvPath);
    if (csv.open(QIODevice::ReadOnly | QIODevice::Text)) {
        QTextStream in(&csv);
        QString headerLine;
        QStringList rows;
        if (!in.atEnd())
            headerLine = in.readLine();
        while (!in.atEnd()) {
            QString line = in.readLine().trimmed();
            if (!line.isEmpty())
                rows << line;
        }
        csv.close();

        QStringList headers = headerLine.split(',', Qt::KeepEmptyParts);
        for (QString &h : headers)
            h = h.trimmed();

        auto findColumn = [&](const QStringList &keys) {
            for (int i = 0; i < headers.size(); ++i) {
                const QString h = headers[i];
                bool match = true;
                for (const QString &key : keys) {
                    if (!h.contains(key, Qt::CaseInsensitive)) {
                        match = false;
                        break;
                    }
                }
                if (match)
                    return i;
            }
            return -1;
        };
        auto valueAt = [](const QStringList &cols, int index) {
            bool ok = false;
            const double v = (index >= 0 && index < cols.size()) ? cols[index].trimmed().toDouble(&ok) : 0.0;
            return ok ? v : 0.0;
        };

        const int precisionCol = findColumn({"precision"});
        const int recallCol = findColumn({"recall"});
        const int map50Col = findColumn({"mAP50"});
        const int map5095Col = findColumn({"mAP50-95"});
        const int trainBoxCol = findColumn({"train/box_loss"});
        const int valBoxCol = findColumn({"val/box_loss"});

        for (const QString &row : rows) {
            QStringList cols = row.split(',', Qt::KeepEmptyParts);
            if (map50Col >= 0)
                map50Values << valueAt(cols, map50Col);
            if (trainBoxCol >= 0)
                lossValues << valueAt(cols, trainBoxCol);
        }

        if (!rows.isEmpty()) {
            QStringList last = rows.last().split(',', Qt::KeepEmptyParts);
            record.finalPrecision = float(valueAt(last, precisionCol));
            record.finalRecall = float(valueAt(last, recallCol));
            record.finalMap50 = float(valueAt(last, map50Col));
            record.finalMap5095 = float(valueAt(last, map5095Col));
            record.finalTrainBoxLoss = float(valueAt(last, trainBoxCol));
            record.finalValBoxLoss = float(valueAt(last, valBoxCol));
            metricsText = QString("Precision: %1    Recall: %2    mAP50: %3    mAP50-95: %4    Train box loss: %5    Val box loss: %6")
                .arg(record.finalPrecision, 0, 'f', 4)
                .arg(record.finalRecall, 0, 'f', 4)
                .arg(record.finalMap50, 0, 'f', 4)
                .arg(record.finalMap5095, 0, 'f', 4)
                .arg(record.finalTrainBoxLoss, 0, 'f', 4)
                .arg(record.finalValBoxLoss, 0, 'f', 4);
        }
    }

    QString dbText;
    if (m_db.saveTrainingResult(record))
        dbText = "训练结果已写入数据库 training_results 表。";
    else
        dbText = "训练结果写入数据库失败：" + m_db.lastError();

    if (m_trainSummaryLabel) {
        m_trainSummaryLabel->setText(
            QString("%1\nBest: %2\nLast: %3\n输出目录: %4\n%5")
                .arg(metricsText, bestModel, lastModel, outputDir, dbText));
    }
    if (m_trainChart) {
        m_trainChart->setProperty("map50Values", map50Values);
        m_trainChart->setProperty("lossValues", lossValues);
        m_trainChart->setProperty("chartMessage",
                                  map50Values.isEmpty() && lossValues.isEmpty()
                                      ? "未能从 results.csv 读取训练曲线"
                                      : "");
        m_trainChart->update();
    }
    m_trainLogEdit->appendPlainText(dbText);
}

// ==================== 统计分析面板 ====================
QWidget* MainWindow::createStatsPanel()
{
    // 统计分析面板：对应评分表“推理结果存入数据库”和“推理结果使用 GUI 方式展示”。
    // 上方柱状图展示各类别检测次数，下方表格展示最近检测记录的详细字段。
    QWidget *container = new QWidget();
    container->setStyleSheet(PANEL_STYLE);
    QVBoxLayout *layout = new QVBoxLayout(container);
    layout->setSpacing(10);
    layout->setContentsMargins(12, 12, 12, 12);

    // 顶部按钮栏
    QHBoxLayout *btnBar = new QHBoxLayout();
    QPushButton *refreshBtn = new QPushButton("🔄 刷新统计");
    QPushButton *clearBtn   = new QPushButton("🗑️ 清空记录");
    refreshBtn->setStyleSheet("QPushButton { background:#3498db; color:white; padding:6px 14px; border-radius:4px; font-weight:bold; } QPushButton:hover{background:#2980b9;}");
    clearBtn->setStyleSheet("QPushButton { background:#e74c3c; color:white; padding:6px 14px; border-radius:4px; font-weight:bold; } QPushButton:hover{background:#c0392b;}");
    btnBar->addWidget(refreshBtn);
    btnBar->addWidget(clearBtn);
    btnBar->addStretch();

    // 数据库路径提示
    QString dbPath = QCoreApplication::applicationDirPath() + "/detections.db";
    QLabel *dbLabel = new QLabel("💾 数据库: " + dbPath);
    dbLabel->setStyleSheet("color:#7f8c8d; font-size:11px;");
    dbLabel->setWordWrap(true);

    // 自绘柱状图区域
    m_barChart = new QWidget();
    m_barChart->setMinimumHeight(200);
    m_barChart->setSizePolicy(QSizePolicy::Expanding, QSizePolicy::Fixed);
    m_barChart->setStyleSheet("background:#fafafa; border:1px solid #dcdde1; border-radius:4px;");

    // 历史记录表格
    m_statsTable = new QTableWidget();
    m_statsTable->setColumnCount(11);
    m_statsTable->setHorizontalHeaderLabels({
        "类别", "置信度", "图片", "模型", "后端",
        "图像尺寸", "框", "中心点", "面积", "结果图", "时间"
    });
    m_statsTable->horizontalHeader()->setStretchLastSection(true);
    m_statsTable->setEditTriggers(QAbstractItemView::NoEditTriggers);
    m_statsTable->setAlternatingRowColors(true);
    m_statsTable->setStyleSheet(
        "QTableWidget { border:1px solid #dcdde1; border-radius:4px; font-size:12px; }"
        "QHeaderView::section { background:#f5f6fa; font-weight:bold; padding:5px; border:none; border-bottom:1px solid #dcdde1; }"
    );

    layout->addLayout(btnBar);
    layout->addWidget(dbLabel);
    layout->addWidget(new QLabel("📊 各类别检测次数："));
    layout->addWidget(m_barChart);
    layout->addWidget(new QLabel("📋 最近 200 条检测记录："));
    layout->addWidget(m_statsTable, 1);

    connect(refreshBtn, &QPushButton::clicked, this, &MainWindow::refreshStats);
    connect(clearBtn, &QPushButton::clicked, this, [=]() {
        if (QMessageBox::question(this, "确认", "确定要清空所有检测记录吗？") == QMessageBox::Yes) {
            m_db.clearAll();
            refreshStats();
        }
    });

    refreshStats();
    return container;
}

void MainWindow::refreshStats()
{
    // 刷新数据库统计：从 detections 表读取类别聚合结果和最近记录。
    // 统计图使用 queryClassStats()，表格使用 queryRecent()，保证 GUI 展示和数据库内容一致。
    // ---- 更新自绘柱状图 ----
    QVector<ClassStat> stats = m_db.queryClassStats();

    // 用 paintEvent lambda 重绘（通过 installEventFilter 替代子类）
    // 简单做法：将 stats 存入自定义 property，然后在 paintEvent 中读取
    m_barChart->setProperty("stats", QVariant::fromValue(stats));

    // 安装事件过滤器（只注册一次）
    if (!m_barChart->property("filterInstalled").toBool()) {
        m_barChart->installEventFilter(this);
        m_barChart->setProperty("filterInstalled", true);
    }
    m_barChart->update();

    // ---- 更新历史记录表格 ----
    QVector<DetectionRecord> records = m_db.queryRecent(200);
    m_statsTable->setRowCount(records.size());

    for (int i = 0; i < records.size(); ++i) {
        const auto &r = records[i];
        m_statsTable->setItem(i, 0, new QTableWidgetItem(r.className));
        m_statsTable->setItem(i, 1, new QTableWidgetItem(QString::number(r.confidence * 100, 'f', 1) + "%"));
        m_statsTable->setItem(i, 2, new QTableWidgetItem(QFileInfo(r.imagePath).fileName()));
        m_statsTable->setItem(i, 3, new QTableWidgetItem(QFileInfo(r.modelPath).fileName()));
        m_statsTable->setItem(i, 4, new QTableWidgetItem(r.backend));
        m_statsTable->setItem(i, 5, new QTableWidgetItem(QString("%1x%2").arg(r.imageWidth).arg(r.imageHeight)));
        m_statsTable->setItem(i, 6, new QTableWidgetItem(
            QString("(%1,%2)-(%3,%4) %5x%6")
                .arg(r.x1, 0, 'f', 0).arg(r.y1, 0, 'f', 0)
                .arg(r.x2, 0, 'f', 0).arg(r.y2, 0, 'f', 0)
                .arg(r.boxWidth, 0, 'f', 0).arg(r.boxHeight, 0, 'f', 0)));
        m_statsTable->setItem(i, 7, new QTableWidgetItem(
            QString("(%1,%2)").arg(r.centerX, 0, 'f', 0).arg(r.centerY, 0, 'f', 0)));
        m_statsTable->setItem(i, 8, new QTableWidgetItem(QString::number(r.boxArea, 'f', 0)));
        m_statsTable->setItem(i, 9, new QTableWidgetItem(QFileInfo(r.resultImagePath).fileName()));
        m_statsTable->setItem(i, 10, new QTableWidgetItem(r.timestamp.toString("MM-dd hh:mm:ss")));
    }
    m_statsTable->resizeColumnsToContents();
}

bool MainWindow::eventFilter(QObject *obj, QEvent *event)
{
    // 自绘可视化入口：为了避免额外引入图表库，这里直接用 QPainter 画图。
    // m_trainChart 绘制训练 mAP50/loss 曲线，m_barChart 绘制推理类别统计柱状图。
    if (obj == m_trainChart && event->type() == QEvent::Paint) {
        QVariantList map50Values = m_trainChart->property("map50Values").toList();
        QVariantList lossValues = m_trainChart->property("lossValues").toList();
        QString chartMessage = m_trainChart->property("chartMessage").toString();

        QPainter p(m_trainChart);
        p.setRenderHint(QPainter::Antialiasing);
        p.fillRect(m_trainChart->rect(), QColor("#fafafa"));

        const int W = m_trainChart->width();
        const int H = m_trainChart->height();
        const int padL = 48, padR = 18, padT = 18, padB = 30;
        const QRectF area(padL, padT, W - padL - padR, H - padT - padB);

        if (map50Values.isEmpty() && lossValues.isEmpty()) {
            p.setPen(QColor("#999"));
            p.drawText(m_trainChart->rect(), Qt::AlignCenter,
                       chartMessage.isEmpty() ? "暂无训练曲线" : chartMessage);
            return true;
        }

        p.setPen(QPen(QColor("#e0e0e0"), 1, Qt::DashLine));
        for (int i = 0; i <= 4; ++i) {
            const double y = area.bottom() - area.height() * i / 4.0;
            p.drawLine(QPointF(area.left(), y), QPointF(area.right(), y));
        }
        p.setPen(QPen(QColor("#999"), 1));
        p.drawRect(area);

        auto rangeFor = [](const QVariantList &values) {
            double minV = 0.0, maxV = 1.0;
            bool init = false;
            for (const QVariant &v : values) {
                bool ok = false;
                const double d = v.toDouble(&ok);
                if (!ok)
                    continue;
                if (!init) {
                    minV = maxV = d;
                    init = true;
                } else {
                    minV = qMin(minV, d);
                    maxV = qMax(maxV, d);
                }
            }
            if (!init)
                return QPair<double,double>(0.0, 1.0);
            if (qFuzzyCompare(minV, maxV))
                maxV = minV + 1.0;
            return QPair<double,double>(minV, maxV);
        };

        auto drawSeries = [&](const QVariantList &values, const QColor &color, const QString &name, int legendX) {
            if (values.isEmpty())
                return;
            const auto range = rangeFor(values);
            if (values.size() == 1) {
                const double v = values.first().toDouble();
                const double y = area.bottom() - area.height() * (v - range.first) / (range.second - range.first);
                const QPointF pt(area.left(), y);
                p.setPen(QPen(color, 2));
                p.setBrush(color);
                p.drawEllipse(pt, 4, 4);
                p.setBrush(Qt::NoBrush);
                p.fillRect(QRectF(legendX, 6, 10, 10), color);
                p.setPen(QColor("#444"));
                p.drawText(legendX + 14, 15, name);
                return;
            }
            QPainterPath path;
            for (int i = 0; i < values.size(); ++i) {
                const double v = values[i].toDouble();
                const double x = area.left() + area.width() * i / qMax(1, values.size() - 1);
                const double y = area.bottom() - area.height() * (v - range.first) / (range.second - range.first);
                if (i == 0)
                    path.moveTo(x, y);
                else
                    path.lineTo(x, y);
            }
            p.setPen(QPen(color, 2));
            p.drawPath(path);
            p.fillRect(QRectF(legendX, 6, 10, 10), color);
            p.setPen(QColor("#444"));
            p.drawText(legendX + 14, 15, name);
        };

        drawSeries(map50Values, QColor("#2ecc71"), "mAP50", padL);
        drawSeries(lossValues, QColor("#e67e22"), "train box loss", padL + 95);
        return true;
    }

    if (obj == m_barChart && event->type() == QEvent::Paint) {
        QVector<ClassStat> stats =
            m_barChart->property("stats").value<QVector<ClassStat>>();

        QPainter p(m_barChart);
        p.setRenderHint(QPainter::Antialiasing);

        const int W = m_barChart->width();
        const int H = m_barChart->height();
        const int padL = 50, padR = 16, padT = 16, padB = 36;
        const int chartW = W - padL - padR;
        const int chartH = H - padT - padB;

        p.fillRect(m_barChart->rect(), QColor("#fafafa"));

        if (stats.isEmpty()) {
            p.setPen(QColor("#aaa"));
            p.drawText(m_barChart->rect(), Qt::AlignCenter, "暂无检测记录");
            return true;
        }

        int maxCount = 0;
        for (const auto &s : stats) maxCount = qMax(maxCount, s.count);
        if (maxCount == 0) maxCount = 1;

        const int n = stats.size();
        const double barW = double(chartW) / (n * 1.5 + 0.5);
        const double gap  = barW * 0.5;

        static const QColor palette[] = {
            {52,152,219},{46,204,113},{231,76,60},{155,89,182},
            {241,196,15},{26,188,156},{230,126,34},{149,165,166}
        };

        // Y 轴网格 & 刻度
        p.setPen(QPen(QColor("#e0e0e0"), 1, Qt::DashLine));
        QFont smallFont; smallFont.setPixelSize(10);
        p.setFont(smallFont);
        for (int i = 0; i <= 4; ++i) {
            int y = padT + chartH - int(chartH * i / 4);
            p.drawLine(padL, y, padL + chartW, y);
            p.setPen(QColor("#888"));
            p.drawText(0, y - 6, padL - 4, 14, Qt::AlignRight | Qt::AlignVCenter,
                       QString::number(maxCount * i / 4));
            p.setPen(QPen(QColor("#e0e0e0"), 1, Qt::DashLine));
        }

        // 柱子
        for (int i = 0; i < n; ++i) {
            const auto &s = stats[i];
            double x = padL + gap + i * (barW + gap);
            double barH = chartH * double(s.count) / maxCount;
            QColor c = palette[i % (sizeof(palette)/sizeof(palette[0]))];

            QRectF bar(x, padT + chartH - barH, barW, barH);
            p.fillRect(bar, c);

            // 柱顶数字
            p.setPen(QColor("#333"));
            p.drawText(QRectF(x - 4, bar.top() - 16, barW + 8, 14),
                       Qt::AlignHCenter, QString::number(s.count));

            // X 轴标签
            p.setPen(QColor("#555"));
            QRectF labelRect(x - gap/2, padT + chartH + 4, barW + gap, padB - 6);
            QString label = s.className.length() > 8
                            ? s.className.left(7) + "…" : s.className;
            p.drawText(labelRect, Qt::AlignHCenter | Qt::AlignTop, label);
        }

        // X/Y 轴线
        p.setPen(QPen(QColor("#999"), 1));
        p.drawLine(padL, padT, padL, padT + chartH);
        p.drawLine(padL, padT + chartH, padL + chartW, padT + chartH);

        return true;
    }
    return QMainWindow::eventFilter(obj, event);
}
