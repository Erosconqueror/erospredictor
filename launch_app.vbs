Option Explicit
Dim fso, shell, root, python, command, arg
Set fso = CreateObject("Scripting.FileSystemObject")
Set shell = CreateObject("WScript.Shell")
root = fso.GetParentFolderName(WScript.ScriptFullName)
python = fso.BuildPath(root, "env\Scripts\pythonw.exe")
If Not fso.FileExists(python) Then
    MsgBox "Run install.bat first.", 16, "Erospredictor"
    WScript.Quit 1
End If
command = Chr(34) & python & Chr(34) & " " & Chr(34) & fso.BuildPath(root, "erospredictor\launch_app.py") & Chr(34)
For Each arg In WScript.Arguments
    If arg = "--no-update" Then command = command & " --no-update"
Next
shell.Run command, 0, False
