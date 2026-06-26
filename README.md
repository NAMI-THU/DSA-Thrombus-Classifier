# DSA-Thrombus-Classifier
PoC demonstration tool to use CNNs to classify digital subtraction angiography images of the brain into thrombus-free and non-thrombus-free.
User application which uses [Mittmann et al.](https://pubmed.ncbi.nlm.nih.gov/35604489/)'s classifier.
We describe this application in our paper [Towards clinical translation of deep-learning based classification of DSA image sequences for stroke treatment](https://arxiv.org/abs/2306.06207).

***This tool only represents a proof of concept and is no medical product!***

## Overview
The application has two parts:

- a **frontend UI** (WPF, .NET 10) that the user interacts with, and
- a **Python backend service** (Flask + PyTorch) that performs the actual classification and exposes it over a local HTTP port (default `127.0.0.1:5000`).

For distribution both parts are bundled, so that **no Python, no virtual environment and no separate .NET runtime** are required on the target machine.

## Installation and usage (recommended)
1. Download the latest installer from the [Releases page](https://github.com/NAMI-THU/DSA-Thrombus-Classifier/releases).
   - **Offline installer (CUDA)** – a single, large (~2 GB) setup with everything bundled; needs no internet. The CUDA build also runs on machines without an NVIDIA GPU (it falls back to CPU automatically).
2. Run the installer. It installs **per user and needs no administrator rights**.
3. Start the application from the **Start-menu or desktop shortcut**.

> [!NOTE]
> That is all: launching the UI automatically starts the backend, waits for it (a small splash screen is shown), and then opens the main window. Closing the UI stops the backend again.

> [!IMPORTANT]
> You still need the **pretrained models** (they are not bundled). Download `Models.zip` from the [Open Science Framework](https://osf.io/n8k4r/) (`Demonstrator` directory) and keep its structure: a `Models` folder containing a `frontal` and a `lateral` subfolder (e.g. `Models/frontal/final_model.pt` and `Models/lateral/final_model.pt`). On first use, point the application to that `Models` folder via *Select Model Folder*; the selection is remembered across restarts.

### Using the classifier
Select the frontal and lateral image sequence respectively using the *Browse* buttons. NIfTI and DICOM are supported; for DICOM you first need to convert the file using the conversion button. Once both sequences are selected, the application displays a mid-sequence preview and pre-loads the images in the backend. You are then ready to run the classification using the round centre button. The raw output of each model is shown at the bottom; the mean of both is compared against the threshold to make the decision.

You might want to change the threshold that decides whether a classification counts as thrombus-free or non-thrombus-free. By default we recommend a threshold of `0.57`, which optimises a trade-off between the different metrics.

## How the backend is started (and the fallback)
The UI manages the backend itself — there is no separate launcher script:

- On startup the UI first checks whether a backend is already answering on `AiServiceUrl`. If so, it **reuses** that instance.
- Otherwise it starts the bundled backend executable, polls until it is ready (up to 90 seconds), then shows the main window.
- When the UI exits, it stops the backend it started (a backend that was already running is left untouched).

The backend executable is located in this order:

1. If `ServiceExePath` in `appsettings.json` is set, that path is used.
2. Otherwise the UI looks for `..\Backend\BackendService\BackendService.exe` relative to the UI executable — the layout the installer creates.

## Manual / development start
For local development you typically run the two parts yourself. Because the UI reuses an already-running backend, simply start the backend **first**:

1. **Set up the Python environment once:** run `Backend/setup.bat` (creates `Backend/venv` and installs `requirements.txt`). Requires **Python 3.12**.
2. **Start the backend:** run `Backend/RunServer.bat`, or, inside the activated venv, `python server.py`. It serves on `127.0.0.1:5000`.
3. **Start the UI:** run it from your IDE, via `dotnet run --project UI`, or launch an already-built `UI/UI.exe`. The UI detects the running backend and uses it instead of spawning its own.

Building the UI requires the **.NET 10 SDK**.

## Settings
The UI reads `appsettings.json` (located next to `UI.exe`).

| Option | Description |
| ----------- | ----------- |
| `AiServiceUrl` | Address and port where the Python backend serves. The default `127.0.0.1:5000` is correct when the backend runs on the same machine. |
| `ServiceExePath` | Optional explicit path to the backend executable. If empty (default), the UI starts the bundled backend at `..\Backend\BackendService\BackendService.exe`. Set this only if your backend lives elsewhere. |
| `PlastimatchPath` | Path to the [plastimatch](https://plastimatch.org/) executable (used for DICOM conversion). If no valid path is given (default), the application looks in the working directory for the executable. |
| `ModelsEvaluationDirectory` | Path to the test results used to calculate the metrics. By default the application looks for a folder named `TestResults` in the working directory. |
| `EnableEvaluationSetup` | If set to `true`, the application logs all model outputs (evaluation mode). |
| `LogPath` | When `EnableEvaluationSetup` is `true`, the folder where the log files are written. Defaults to the working directory. |

*Note:* both installers preserve an existing `appsettings.json` on upgrade (the bundled default is only written if none is present), so user configuration is not overwritten.

## Building
### UI (.NET 10, WPF)
- Install the **.NET 10 SDK**.
- Include `SimpleITKCSharpManaged.dll` and `SimpleITKCSharpNative.dll` in the `UI` folder in order to compile it. Download `SimpleITK-x.x.x-CSharp-win64-x64.zip` from the [SimpleITK releases](https://github.com/SimpleITK/SimpleITK/releases), unpack it and copy both DLLs into the `UI` folder.
- Publish self-contained so the target needs no .NET runtime:
  ```
  dotnet publish UI/UI.csproj -c Release -r win-x64 --self-contained true ^
     -p:PublishSingleFile=true -p:IncludeNativeLibrariesForSelfExtract=true
  ```

### Backend (PyInstaller bundle)
- Run `Backend/build_exe.bat cpu` or `Backend/build_exe.bat gpu` (requires **Python 3.12**). This produces a standalone bundle in `Backend/dist/BackendService-cpu` or `Backend/dist/BackendService-cuda` — no Python or venv is needed on the target machine.

### Installer (Inno Setup 6.x)
- `Installer/DSA-Thrombus-Classifier-Offline.iss` — offline installer with the CUDA build bundled directly into the setup.
Place BackendService-cuda and the Release-compiled UI folder inside Installer/ next to the .iss Script. Build the Script using Inno Setup 6 (takes some time to compress everything). You will get an installer that provides the entire application (without the models). One exe: UI.exe is sufficient, it will launch the backend itself.

## Attribution
Icon made by Freepik from www.flaticon.com

## Citation
If you like to use this tool or wish to refer to our work, please do so by citing:
```
@InProceedings{10.1007/978-3-658-41657-7_22,
	author="Baumg{\"a}rtner, Timo
	and Mittmann, Benjamin J.
	and Malzacher, Till
	and Ro{\ss}kopf, Johannes
	and Braun, Michael
	and Schmitz, Bernd
	and Franz, Alfred M.",
	editor="Deserno, Thomas M.
	and Handels, Heinz
	and Maier, Andreas
	and Maier-Hein, Klaus
	and Palm, Christoph
	and Tolxdorff, Thomas",
	title="Towards Clinical Translation of Deep Learning-based Classification of DSA Image Sequences for Stroke Treatment",
	booktitle="Bildverarbeitung f{\"u}r die Medizin 2023",
	year="2023",
	publisher="Springer Fachmedien Wiesbaden",
	address="Wiesbaden",
	pages="95--101",
	abstract="In the event of stroke, a catheter-guided procedure (thrombectomy) is used to remove blood clots. Feasibility of machine learning based automatic classifications for thrombus detection on digital substraction angiography (DSA) sequences has been demonstrated. It was however not used live in the clinic, yet. We present an open-source tool for automatic thrombus classification and test it on three selected clinical cases regarding functionality and classification runtime. With our trained model all large vessel occlusions in the M1 segment were correctly classified. One small remaining M3 thrombus was not detected. Runtime was in the range from 1 to 10 seconds depending on the used hardware. We conclude that our open-source software tool enables clinical staff to classify DSA sequences in (close to) realtime and can be used for further studies in clinics.",
	isbn="978-3-658-41657-7"
}
```
