Option Explicit
Dim fso, shell, root, python, command
Set fso = CreateObject("Scripting.FileSystemObject")
Set shell = CreateObject("WScript.Shell")
root = fso.GetParentFolderName(WScript.ScriptFullName)
python = fso.BuildPath(root, "env\Scripts\pythonw.exe")
If Not fso.FileExists(python) Then
    MsgBox "Run install.bat first.", 16, "Caedrel AI"
    WScript.Quit 1
End If
command = Chr(34) & python & Chr(34) & " " & Chr(34) & fso.BuildPath(root, "caedrel_ai\run.py") & Chr(34)
shell.CurrentDirectory = root
shell.Run command, 0, False
