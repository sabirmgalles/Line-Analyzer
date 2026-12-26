' AI Line Analyzer - Created by Sabir Mgalles
Option Explicit
Dim sh, fso, dossier, code, lien
Set sh = CreateObject("WScript.Shell")
Set fso = CreateObject("Scripting.FileSystemObject")
dossier = fso.GetParentFolderName(WScript.ScriptFullName)
sh.CurrentDirectory = dossier

' Raccourci avec icone sur le Bureau
Set lien = sh.CreateShortcut(sh.SpecialFolders("Desktop") & "\AI Line Analyzer.lnk")
lien.TargetPath = sh.ExpandEnvironmentStrings("%SystemRoot%\System32\wscript.exe")
lien.Arguments = """" & WScript.ScriptFullName & """"
lien.WorkingDirectory = dossier
lien.IconLocation = dossier & "\assets\icon.ico"
lien.Save

On Error Resume Next
code = sh.Run("pyw -3 """ & dossier & "\lancer.pyw""", 0, False)
If Err.Number <> 0 Then
  Err.Clear
  code = sh.Run("pythonw """ & dossier & "\lancer.pyw""", 0, False)
End If
If Err.Number <> 0 Then
  MsgBox "Python 3.11 ou plus est requis (une seule fois)." & vbCrLf & "La page de telechargement va s'ouvrir : cochez 'Add python.exe to PATH', installez, puis recliquez sur l'icone.", 48, "AI Line Analyzer"
  sh.Run "https://www.python.org/downloads/"
End If
