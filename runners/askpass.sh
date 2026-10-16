#!/bin/sh
# sudo calls this when it needs the password (see SUDO_ASKPASS in sudo(8)).
cat "$MAC_CRED"
