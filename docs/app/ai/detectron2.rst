Detectron2
=======================

简介
----

Detectron2 是 Facebook AI Research 开源的计算机视觉库，它是基于 PyTorch 框架构建的。Detectron2 提供了一系列丰富的功能和灵活的组件，用于实现图像和视频中的目标检测、实例分割、关键点检测等任务。

Detectron2 构建在 Detectron 的基础上，并进行了全面的重写和重构，以提供更高的性能、更好的模块化设计和更强的扩展性。它采用了现代化的模型架构，如 Faster R-CNN、Mask R-CNN、Panoptic FPN 等，并提供了训练和推理的各种工具和接口。

这个文档将介绍如何在思源一号上安装GPU版Detectron2，并在A100加速卡上运行Inference Demo。


安装Detectron2
----------------

先在 CPU 节点准备 Conda 环境和源码，再到 A100 节点加载 CUDA，编译 GPU 版 Detectron2。

申请计算节点：

.. code:: bash

    $ srun -p 64c512g -n 1 --pty /bin/bash

在计算节点上加载模块，创建并激活 ```detectron2``` 环境：

.. code:: bash

    $ module load miniconda3
    $ conda create -n detectron2 --override-channels -c pytorch -c nvidia -c conda-forge python=3.10 pip pytorch==2.0.1 torchvision==0.15.2 torchaudio==2.0.2 pytorch-cuda=11.8 "numpy<2" "mkl<2024.1"
    $ source activate detectron2
    $ python -c "import torch; print(torch.__version__, torch.version.cuda)"

请先核对 PyTorch 2.0.1 和 CUDA 11.8 的版本，再继续安装。此处按历史算例选择 NumPy 1.x，并限制 MKL 版本，避免旧版 PyTorch 导入时出现 `iJIT_NotifyEvent 错误 <https://github.com/pytorch/pytorch/issues/123097>`__ 。此时仍在 CPU 节点，无需检测显卡。

在没有同名源码目录的工作目录下安装示例用的 OpenCV 和编译依赖。为便于复现，选用与本教程同期的源码版本，其 ``demo.py`` 从同一目录的 ``predictor.py`` 导入 ``VisualizationDemo``。

.. code:: bash

    $ python -m pip install "numpy<2" opencv-python setuptools==80.9.0 wheel
    $ git clone https://github.com/facebookresearch/detectron2.git && git -C detectron2 checkout --detach 7d2e68dbe452fc422268d40ac185ea2609affca8

在上述 CPU 交互会话中执行 ``exit`` 返回登录节点。以下步骤从包含 ``detectron2`` 子目录的目录开始。


在 A100 上编译并运行 Detectron2
---------------------------------

Detectron2 在构建时检查 GPU 和 CUDA 工具包。请在同一次 A100 交互会话中完成编译和测试。

申请A100计算资源：

.. code:: bash

    $ srun -p a100 -N 1 -n 1 --gres=gpu:1 --cpus-per-task=16 --pty /bin/bash

加载cuda模块，激活 ```detectron2``` 环境：

.. code:: bash

    $ module load miniconda3
    $ source activate detectron2
    $ module load cuda/11.8.0

先检查 PyTorch 版本及其使用的 CUDA 版本。``nvidia-smi`` 显示驱动支持的 CUDA 版本上限，两处版本号不必相同。

.. code:: bash

    $ python -c "import torch; print(torch.__version__)"
    2.0.1
    $ python -c "import torch; print(torch.version.cuda)"
    11.8
    $ nvidia-smi | head -4
    +-----------------------------------------------------------------------------+
    | NVIDIA-SMI 525.85.12    Driver Version: 525.85.12    CUDA Version: 12.0     |
    |-------------------------------+----------------------+----------------------+

检查 GPU 和 CUDA 编译环境。确认输出为 ``True`` 和有效的 CUDA 安装路径，且 ``nvcc`` 显示版本 11.8 后再继续。

.. code:: bash

    $ python -c "import torch; from torch.utils.cpp_extension import CUDA_HOME; print(torch.cuda.is_available(), CUDA_HOME)"
    $ nvcc --version

使用已安装 PyTorch 的当前环境编译，检查 ``Detectron2 CUDA Compiler`` 是否可用：

.. code:: bash

    $ MAX_JOBS="$SLURM_CPUS_PER_TASK" python -m pip install --no-build-isolation -e detectron2
    $ cd detectron2/demo
    $ python -m detectron2.utils.collect_env
    $ mkdir -p testimages output

请将测试图片上传至 ``./testimages/test1.jpg``。以下命令将处理结果写入 ``output`` 目录：

.. code:: bash

    $ python demo.py --config-file ../configs/COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml   --input ./testimages/test1.jpg --output ./output/  --opts MODEL.WEIGHTS detectron2://COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x/137849600/model_final_f10217.pkl
    ...
    [08/20 11:29:40 detectron2]: ./testimages/test1.jpg: detected 21 instances in 6.80s 100%|██████████████████████████████████████████████████████████████████████████████| 1/1 [00:07<00:00,  7.17s/it]
    $ ls output/
        test1.jpg
    

以SLURM批处理方式使用Detectron2
--------------------------------

若改用批处理方式，请先执行 ``exit`` 释放交互式 GPU 作业。返回登录节点后进入源码树中的 ``detectron2/demo`` 目录，确认输入图片存在。将以下脚本保存为 ``Detectron2.slurm``，再运行 ``sbatch Detectron2.slurm``。

.. code:: bash

    #!/bin/bash

    #SBATCH --job-name=Detectron2
    #SBATCH --partition=a100
    #SBATCH --nodes=1
    #SBATCH --ntasks-per-node=1
    #SBATCH --cpus-per-task=16
    #SBATCH --gres=gpu:1
    #SBATCH --output=%j.out
    #SBATCH --error=%j.err

    module load miniconda3
    source activate detectron2 || exit 1
    module load cuda/11.8.0

    mkdir -p output
    python demo.py --config-file ../configs/COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml   --input ./testimages/test1.jpg --output ./output/  --opts MODEL.WEIGHTS detectron2://COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x/137849600/model_final_f10217.pkl
    

参考资料
--------

* Detectron2 https://detectron2.readthedocs.io/en/latest/tutorials/install.html
* PyTorch https://pytorch.org
