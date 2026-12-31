; Instalador de Windows, con Inno Setup. Primero hay que armar dist\SIM1D con sim1d.spec.
;   iscc /DVersion=0.1.0 instaladores\sim1d.iss
; Se instala en la cuenta del usuario y por eso no pide permisos de administrador.

[Setup]
AppId={{4BDAFB24-4039-449C-BCAA-AFFD3F935F81}
AppName=SIM1D
AppVersion={#Version}
AppVerName=SIM1D {#Version}
AppPublisher=Tomás Gómez Zuleta
AppPublisherURL=https://github.com/togomezz1/SIM1D
AppSupportURL=https://github.com/togomezz1/SIM1D/issues
VersionInfoVersion={#Version}
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0.17763
DefaultDirName={autopf}\SIM1D
DisableProgramGroupPage=yes
WizardStyle=modern
SetupIconFile=..\build\sim1d\sim1d.ico
UninstallDisplayIcon={app}\SIM1D.exe
Compression=lzma2/max
SolidCompression=yes
OutputDir=..\dist
OutputBaseFilename=SIM1D-Windows

[Languages]
Name: "es"; MessagesFile: "compiler:Languages\Spanish.isl"

[Tasks]
Name: "escritorio"; Description: "{cm:CreateDesktopIcon}"

[InstallDelete]
; Al actualizar, no deben quedar bibliotecas de la versión anterior.
Type: filesandordirs; Name: "{app}\_internal"

[Files]
Source: "..\dist\SIM1D\*"; DestDir: "{app}"; Flags: recursesubdirs ignoreversion

[Icons]
Name: "{autoprograms}\SIM1D"; Filename: "{app}\SIM1D.exe"; AppUserModelID: "SIM1D"
Name: "{autodesktop}\SIM1D"; Filename: "{app}\SIM1D.exe"; Tasks: escritorio; AppUserModelID: "SIM1D"

[Run]
Filename: "{app}\SIM1D.exe"; Description: "{cm:LaunchProgram,SIM1D}"; Flags: nowait postinstall skipifsilent
