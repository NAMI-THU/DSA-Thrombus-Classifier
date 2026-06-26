; =====================================================================
;  DSA-Thrombus-Classifier - OFFLINE installer (CUDA build bundled)
; ---------------------------------------------------------------------
;  Bundles the pre-built CUDA backend + the self-contained UI directly
;  into the setup .exe. No internet connection is needed at install time
;  and there is no CPU/GPU question - the CUDA build is always installed.
;
;  Why the CUDA build is fine for everyone: if no NVIDIA GPU/driver is
;  present, PyTorch simply falls back to CPU at runtime. The only trade-off
;  is size - this setup is large (~2 GB) because the CUDA runtime is
;  included in the bundle.
;
;  Before compiling, place these two folders NEXT TO this .iss file:
;    - BackendService-cuda\   (CUDA PyInstaller output: run build_exe.bat gpu,
;                              then copy dist\BackendService-cuda here)
;    - UI\                     (the self-contained UI publish output)
;
;  Build with Inno Setup 6.x (ISCC.exe).
; =====================================================================

#define AppName       "DSA Thrombus Classifier"
#define AppVersion    "1.4.0"
#define Publisher     "Technische Hochschule Ulm"
#define AppExeFolder  "DSA-Thrombus-Classifier"

; Pre-built bundles to embed (paths relative to this .iss).
#define BackendSourceDir "BackendService-cuda"
#define UiSourceDir      "UI"
#define UiExeRel         "UI\UI.exe"

[Setup]
; NOTE: different AppId than the online installer would normally be the same
; product; keep it identical to the online one if you want them to upgrade each
; other in place. A distinct id is used here so both can be tested side by side.
AppId={{B3F8B2B1-7C4E-4E2A-9C2D-DSA-THROMBUS-0002}
AppName={#AppName}
AppVersion={#AppVersion}
AppPublisher={#Publisher}
; Per-user install: no admin rights required, writable location for logs.
DefaultDirName={userpf}\{#AppExeFolder}
DefaultGroupName={#AppName}
; Show the "Select Destination Location" page so the user can pick the folder.
DisableDirPage=no
DisableProgramGroupPage=yes
OutputBaseFilename=DSA-Thrombus-Classifier-Setup-Offline-CUDA
Compression=lzma2
SolidCompression=yes
WizardStyle=modern
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible

[Languages]
Name: "en"; MessagesFile: "compiler:Default.isl"
Name: "de"; MessagesFile: "compiler:Languages\German.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"

[Files]
; CUDA backend bundle -> {app}\Backend\BackendService\BackendService.exe
Source: "{#BackendSourceDir}\*"; DestDir: "{app}\Backend\BackendService"; \
    Flags: recursesubdirs createallsubdirs ignoreversion
; Self-contained UI -> {app}\UI  (appsettings.json handled separately below).
Source: "{#UiSourceDir}\*"; DestDir: "{app}\UI"; Excludes: "appsettings.json"; \
    Flags: recursesubdirs createallsubdirs ignoreversion
; Keep an existing user appsettings.json on upgrade; install the default only
; if it is not already there.
Source: "{#UiSourceDir}\appsettings.json"; DestDir: "{app}\UI"; \
    Flags: onlyifdoesntexist skipifsourcedoesntexist
; Third-party license notices.
Source: "..\COPYING"; DestDir: "{app}"; Flags: ignoreversion skipifsourcedoesntexist

[Icons]
; The UI starts and supervises the backend itself, so the shortcuts point
; straight at UI.exe - no launcher script needed.
Name: "{group}\{#AppName}"; Filename: "{app}\{#UiExeRel}"; WorkingDir: "{app}\UI"; \
    Comment: "Start the DSA Thrombus Classifier"
Name: "{autodesktop}\{#AppName}"; Filename: "{app}\{#UiExeRel}"; WorkingDir: "{app}\UI"; \
    Tasks: desktopicon
Name: "{group}\Uninstall {#AppName}"; Filename: "{uninstallexe}"

[Run]
; Checkbox on the Finished page: open the OSF model download page in the browser.
; shellexec opens the URL with the default browser; postinstall shows it as a
; checkbox (ticked by default); skipifsilent hides it during silent installs.
Filename: "https://osf.io/n8k4r/"; \
    Description: "Open the model download page (OSF) in the browser"; \
    Flags: postinstall shellexec skipifsilent nowait

[Code]
var
  ModelsInfoPage: TOutputMsgWizardPage;

procedure InitializeWizard;
begin
  { Post-install reminder: the pretrained models are NOT shipped and must be
    downloaded manually. This page appears after the files are installed. }
  ModelsInfoPage := CreateOutputMsgPage(wpInstalling,
    'Pretrained models required',
    'One more step before you can classify',
    'The classifier needs the pretrained models, which are NOT included in this installer.' + #13#10 + #13#10 +
    'Please download "Models.zip" from the Open Science Framework:' + #13#10 +
    '    https://osf.io/n8k4r/   (in the "Demonstrator" directory)' + #13#10 + #13#10 +
    'Extract it so that you get a "Models" folder containing a "frontal" and a "lateral" ' +
    'subfolder (e.g. Models\frontal\final_model.pt and Models\lateral\final_model.pt). ' +
    'You can place this folder anywhere - for example inside the installation folder.' + #13#10 + #13#10 +
    'On the first start, click "Select Model Folder" in the application and point it to ' +
    'that "Models" folder. Your choice is remembered for future starts.');
end;
